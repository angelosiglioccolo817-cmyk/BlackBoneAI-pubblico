import os
import uuid
import yt_dlp
from pathlib import Path

def get_download_path():
    """Restituisce il percorso della cartella Download dell'utente in modo multipiattaforma."""
    if os.name == 'nt':  # Windows
        import winreg
        subkey = r'SOFTWARE\Microsoft\Windows\CurrentVersion\Explorer\Shell Folders'
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, subkey) as key:
            return winreg.QueryValueEx(key, '{374DE290-123f-4565-9164-39c4925e467b}')[0]
    else:  # macOS / Linux
        return os.path.join(str(Path.home()), 'Downloads')

def download_audio(url: str, output_dir: str = None) -> str:
    """
    Scarica l'audio da un URL (es. YouTube) usando yt-dlp e lo salva 
    direttamente nella cartella Download del sistema.
    """
    if output_dir is None:
        output_dir = get_download_path()
        
    os.makedirs(output_dir, exist_ok=True)
    
    # Genera un ID univoco per il nome del file
    file_id = str(uuid.uuid4())[:8]
    output_template = os.path.join(output_dir, f"audio_rvc_{file_id}.%(ext)s")

    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': output_template,
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'wav',
            'preferredquality': '192',
        }],
        'quiet': False,
    }

    print(f"Sto scaricando l'audio da: {url}...")
    print(f"Il file verrà salvato in: {output_dir}")
    
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.extract_info(url, download=True)
        
    downloaded_file = os.path.join(output_dir, f"audio_rvc_{file_id}.wav")
    print(f"Download completato con successo: {downloaded_file}")
    
    return downloaded_file

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        target_url = sys.argv[1]
        download_audio(target_url)
    else:
        print("Uso: python pipeline/download.py <URL>")