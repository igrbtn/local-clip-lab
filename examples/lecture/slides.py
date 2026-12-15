from PIL import Image, ImageDraw, ImageFont

W, H = 1600, 900
F = "/System/Library/Fonts/Supplemental/Arial.ttf"
FB = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
BG, FG, MUTED, BLUE, GREEN, RED, GRAY = (18, 24, 38), (235, 240, 248), (150, 165, 190), (64, 140, 255), (60, 200, 120), (235, 80, 80), (70, 80, 100)


def font(path, size):
    return ImageFont.truetype(path, size)


def base(title):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 10], fill=BLUE)
    d.text((80, 60), title, font=font(FB, 64), fill=FG)
    return im, d


def server(d, x, y, name, db, state):
    col = {"active": GREEN, "passive": BLUE, "down": RED}[state]
    d.rounded_rectangle([x, y, x + 360, y + 300], 24, outline=col, width=6, fill=(28, 36, 56))
    d.text((x + 30, y + 25), name, font=font(FB, 44), fill=FG)
    d.rounded_rectangle([x + 30, y + 110, x + 330, y + 260], 16, fill=col)
    d.text((x + 50, y + 125), db, font=font(FB, 40), fill=BG)
    label = {"active": "активная", "passive": "копия", "down": "отказ"}[state]
    d.text((x + 50, y + 185), label, font=font(F, 36), fill=BG)


s1, d = base("Microsoft Exchange Server")
d.text((80, 170), "Отказоустойчивость почтовых баз", font=font(F, 52), fill=MUTED)
d.text((80, 520), "DAG - группа доступности баз данных", font=font(F, 48), fill=FG)
d.text((80, 600), "Копии каждой базы на нескольких серверах", font=font(F, 48), fill=FG)
s1.save("slide1.png")

s2, d = base("DAG: одна база, несколько копий")
for i, (n, st) in enumerate([("EX01", "active"), ("EX02", "passive"), ("EX03", "passive")]):
    server(d, 120 + i * 480, 300, n, "DB01", st)
d.text((120, 700), "Пользователи работают с активной копией", font=font(F, 44), fill=MUTED)
s2.save("slide2.png")

s3, d = base("Сервер упал: база переезжает")
for i, (n, st) in enumerate([("EX01", "down"), ("EX02", "active"), ("EX03", "passive")]):
    server(d, 120 + i * 480, 300, n, "DB01", st)
d.text((120, 700), "Активная копия за секунды на EX02", font=font(F, 44), fill=MUTED)
s3.save("slide3.png")
