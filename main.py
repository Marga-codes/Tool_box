import sys
import os
import signal
import gc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ui.app import create_app, _css

def _cleanup():
    gc.collect()
    try:
        import torch
        if hasattr(torch, 'cuda') and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
    try:
        import torch_directml
    except ImportError:
        pass

def main():
    app = create_app()
    print("\n" + "=" * 60)
    print("  ImageForge — Editor de Imagen de Alto Nivel")
    print("=" * 60)
    print("  Cargando interfaz...")
    print("  La primera vez puede tardar al importar modulos.")
    print("=" * 60 + "\n")

    def _signal_handler(sig, frame):
        print("\n\nCerrando ImageForge...")
        _cleanup()
        sys.exit(0)

    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    try:
        url = app.launch(
            css=_css,
            server_name="127.0.0.1",
            server_port=7860,
            show_error=True,
        )
        print(f"\nImageForge corriendo en: {url[0]}\n")
        print("Presiona Ctrl+C para cerrar.\n")
        sys.stdout.flush()
    except KeyboardInterrupt:
        print("\n\nCerrando ImageForge...")
    finally:
        _cleanup()

if __name__ == "__main__":
    main()
else:
    main()
