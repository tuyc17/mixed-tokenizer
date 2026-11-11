"""Convert HF ByteLevel vocabulary spellings, not ordinary user text.

HF stores each byte as one Unicode carrier symbol. Calling UTF-8 encode on that
spelling is incorrect: for example 'Ġ' represents byte 0x20, not C4 A0.
Only the trusted offline builder and reference tests need this alphabet.
"""

from types import MappingProxyType


def _make_alphabet() -> tuple[str, ...]:
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    mapping = {value: chr(value) for value in visible}
    extra = 256
    for value in range(256):
        if value not in mapping:
            mapping[value] = chr(extra)
            extra += 1
    return tuple(mapping[value] for value in range(256))


BYTE_TO_CARRIER = _make_alphabet()
CARRIER_TO_BYTE = MappingProxyType({char: value for value, char in enumerate(BYTE_TO_CARRIER)})


def decode_vocab_spelling(spelling: str) -> bytes:
    """Invert the ByteLevel alphabet strictly; never use UTF-8 replacement."""
    if not isinstance(spelling, str) or not spelling:
        raise ValueError("ordinary vocabulary spelling must be a nonempty string")
    try:
        return bytes(CARRIER_TO_BYTE[char] for char in spelling)
    except KeyError:
        raise ValueError("ordinary vocabulary is outside the ByteLevel alphabet") from None
