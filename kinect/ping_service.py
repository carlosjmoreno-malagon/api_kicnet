import platform
import subprocess

class PingService:
    def __init__(self, host="8.8.8.8"):
        self.host = host

    def is_reachable(self, count=1) -> bool:
        """Devuelve True si el host responde al ping."""
        param_count = "-n" if platform.system().lower() == "windows" else "-c"
        cmd = ["ping", param_count, str(count), self.host]
        try:
            result = subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
            return result.returncode == 0
        except Exception:
            return False

if __name__ == "__main__":
    import sys
    host = sys.argv[1] if len(sys.argv) > 1 else "8.8.8.8"
    svc = PingService(host)
    print(f"{host} {'está en línea ✅' if svc.is_reachable() else 'no responde ❌'}")

