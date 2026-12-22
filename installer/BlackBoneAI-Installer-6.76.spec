# -*- mode: python ; coding: utf-8 -*-


a = Analysis(
    ['E:/BlackBoneAI/installer/installer.py'],
    pathex=[],
    binaries=[],
    datas=[('E:/BlackBoneAI/installer/payload', 'payload'), ('E:/BlackBoneAI/requirements-core.txt', '.'), ('E:/BlackBoneAI/requirements.txt', '.'), ('E:/BlackBoneAI/installer/installer.py', '.'), ('E:/BlackBoneAI/installer/install_env.ps1', '.'), ('E:/BlackBoneAI/installer/uninstall.ps1', '.'), ('E:/BlackBoneAI/installer/blackbone.ico', '.')],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='BlackBoneAI-Installer-6.76',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['E:/BlackBoneAI/assets/blackbone.ico'],
)


















