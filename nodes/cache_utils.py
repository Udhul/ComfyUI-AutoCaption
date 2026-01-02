import hashlib


def hash_value(digest: "hashlib._Hash", value) -> None:
    if isinstance(value, dict):
        digest.update(f"dict:{len(value)}".encode())
        for key in sorted(value.keys(), key=str):
            hash_value(digest, key)
            hash_value(digest, value[key])
        return
    if isinstance(value, (list, tuple)):
        digest.update(f"list:{len(value)}".encode())
        for item in value:
            hash_value(digest, item)
        return
    if isinstance(value, (set, frozenset)):
        digest.update(f"set:{len(value)}".encode())
        for item in sorted(value, key=str):
            hash_value(digest, item)
        return
    if isinstance(value, (bytes, bytearray)):
        digest.update(value)
        return
    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numpy"):
        array = value.detach().cpu().numpy()
        digest.update(str(array.shape).encode())
        digest.update(str(array.dtype).encode())
        digest.update(array.tobytes())
        return
    digest.update(str(value).encode())


def hash_inputs(*values) -> str:
    digest = hashlib.sha256()
    for value in values:
        hash_value(digest, value)
    return digest.hexdigest()
