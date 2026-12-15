"""Image-to-video on FastMetal-5B: the first latent frame is the VAE-encoded image, kept clean (t=0).

Usage: python i2v_generate.py <image> <same args as mlx_wan22_generate.py>
"""
import sys

import numpy as np

from paths import FASTMETAL as MODEL, FASTVIDEO_REPO

sys.path.insert(0, str(FASTVIDEO_REPO))


def encode_image(path: str, height: int, width: int, tail: bool = False) -> np.ndarray:
    import torch
    from diffusers import AutoencoderKLWan
    from PIL import Image

    from fastvideo.mlx_runtime.wan_vae import WanVAEConfigView

    img = Image.open(path).convert("RGB")
    scale = max(width / img.width, height / img.height)
    img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    left, top = (img.width - width) // 2, (img.height - height) // 2
    img = img.crop((left, top, left + width, top + height))
    x = torch.from_numpy(np.asarray(img)).float().div(127.5).sub(1.0).permute(2, 0, 1)[None, :, None]
    if tail:
        # a non-first latent frame covers 4 video frames: encode a 1+4 frame still and keep the second latent
        x = x.repeat(1, 1, 5, 1, 1)
    cfg = WanVAEConfigView.from_vae_dir(MODEL / "vae")
    vae = AutoencoderKLWan.from_pretrained(MODEL / "vae", torch_dtype=torch.float32, local_files_only=True).eval()
    with torch.no_grad():
        z = vae.encode(x).latent_dist.mode()
    mean = torch.tensor(cfg.latents_mean).view(1, -1, 1, 1, 1)
    std = torch.tensor(cfg.latents_std).view(1, -1, 1, 1, 1)
    z = (z - mean) / std
    return (z[:, :, 1:2] if tail else z).numpy().astype(np.float32)


def main() -> None:
    image = sys.argv.pop(1)
    last_image = None
    if "--last" in sys.argv:
        i = sys.argv.index("--last")
        last_image = sys.argv[i + 1]
        del sys.argv[i:i + 2]
    args = sys.argv[1:]
    height = int(args[args.index("--height") + 1])
    width = int(args[args.index("--width") + 1])
    z_np = encode_image(image, height, width)
    zl_np = encode_image(last_image, height, width, tail=True) if last_image else None
    print(f"[i2v] image latent {z_np.shape}, last frame pinned: {zl_np is not None}", flush=True)

    import mlx.core as mx

    from fastvideo.mlx_runtime import wan22_sample as ws
    from fastvideo.mlx_runtime.sampling import dmd_step, pred_noise_to_pred_video

    def sample_i2v(model, encoder_hidden_states, noise_latents, freqs_cis, *, dmd_denoising_steps=None,
                   flow_shift=5.0, warp_denoising_step=True, seed=0):
        schedule, timesteps = ws.build_wan22_dmd_schedule(
            dmd_denoising_steps, flow_shift=flow_shift, warp_denoising_step=warp_denoising_step)
        rng = np.random.default_rng(seed)
        z = mx.array(z_np)
        zl = mx.array(zl_np) if zl_np is not None else None
        batch, _c, frames, h, w = noise_latents.shape
        assert z.shape[3:] == (h, w), (z.shape, noise_latents.shape)
        pt, ph, pw = model.patch_size
        per_frame = (h // ph) * (w // pw)
        tokens = (frames // pt) * per_frame

        def pin(lat):
            if zl is None:
                return mx.concatenate([z.astype(lat.dtype), lat[:, :, 1:]], axis=2)
            return mx.concatenate([z.astype(lat.dtype), lat[:, :, 1:-1], zl.astype(lat.dtype)], axis=2)

        latents = pin(noise_latents)
        last = len(timesteps) - 1
        for i, t in enumerate(timesteps):
            clean = mx.zeros((batch, per_frame))
            mid = mx.full((batch, tokens - per_frame * (2 if zl is not None else 1)), float(t))
            ts = mx.concatenate([clean, mid] + ([clean] if zl is not None else []), axis=1).astype(mx.float32)
            pred = model(latents.astype(mx.float16), encoder_hidden_states, ts, freqs_cis)
            ni, pn = latents.astype(mx.float32), pred.astype(mx.float32)
            if i < last:
                renoise = mx.array(rng.standard_normal(tuple(latents.shape)).astype(np.float32))
                new = dmd_step(latents=ni, noise_input_latent=ni, pred_noise=pn, schedule=schedule,
                               timestep=float(t), next_timestep=float(timesteps[i + 1]), noise=renoise)
            else:
                new = pred_noise_to_pred_video(pn, ni, schedule.sigma_for(float(t)))
            latents = pin(new.astype(latents.dtype))
            mx.eval(latents)
        return latents

    ws.sample_wan22_dmd = sample_i2v
    from examples.inference.basic import mlx_wan22_generate as gen
    gen.main()


if __name__ == "__main__":
    main()
