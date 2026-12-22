"""
Condivisione: codice QR per aprire BlackBone AI dal telefono.

Il QR viene generato qui, lato motore: non serve alcuna libreria JavaScript nel frontend
e il codice non passa da servizi esterni (nessun tracciamento, tutto in locale).
"""
import io


def qr_svg(data: str, border: int = 2) -> str:
    """Codice QR in SVG (nitido a qualsiasi dimensione)."""
    import qrcode
    from qrcode.image.svg import SvgPathImage
    img = qrcode.make(data, image_factory=SvgPathImage, border=border)
    buf = io.BytesIO()
    img.save(buf)
    return buf.getvalue().decode("utf-8", errors="replace")


def qr_png(data: str, border: int = 2, scale: int = 8) -> bytes:
    """Codice QR in PNG (per salvare o condividere)."""
    import qrcode
    img = qrcode.make(data, border=border)
    img = img.resize((img.width * scale, img.height * scale))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
