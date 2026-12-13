"""Create local keys once. Never embed a bearer token in the APK."""
import argparse
import ipaddress
import os
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

PRIVATE = Path(__file__).resolve().parent / "private"
NETWORKS = tuple(map(ipaddress.ip_network, ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")))


def validate_address(value):
    ip = ipaddress.IPv4Address(value)
    if value != "127.0.0.1" and not any(ip in network for network in NETWORKS):
        raise ValueError("Use loopback or this server's private IPv4 address")
    return ip


def initialize(directory, address):
    ip = validate_address(address)
    directory.mkdir(mode=0o700, exist_ok=False)
    key = rsa.generate_private_key(public_exponent=65537, key_size=3072)
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Local R1")])
    now = datetime.now(timezone.utc)
    cert = (x509.CertificateBuilder()
            .subject_name(subject).issuer_name(subject)
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(minutes=5))
            .not_valid_after(now + timedelta(days=365))
            .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ip)]), critical=False)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .sign(key, hashes.SHA256()))
    files = {
        "gateway.key": key.private_bytes(serialization.Encoding.PEM,
                                        serialization.PrivateFormat.PKCS8,
                                        serialization.NoEncryption()),
        "gateway.pem": cert.public_bytes(serialization.Encoding.PEM),
        "host.txt": f"{ip}:8445".encode(),
        "pair": secrets.token_hex(32).encode(),
    }
    for name, data in files.items():
        with os.fdopen(os.open(directory / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as out:
            out.write(data)
    print(f"Gateway: wss://{ip}:8445/r1")
    print("Certificate SHA-256:", cert.fingerprint(hashes.SHA256()).hex(":"))
    print("Keep r1/private/ outside version control and restrict its permissions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bind", required=True, help="Private IPv4 of the gateway; loopback for tests")
    try:
        initialize(PRIVATE, parser.parse_args().bind)
    except FileExistsError:
        parser.error("r1/private/ already exists; refusing to overwrite pairing or signing keys")
