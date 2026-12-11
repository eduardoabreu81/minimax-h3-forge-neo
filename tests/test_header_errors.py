import tempfile
import unittest
from pathlib import Path

from forge_h3.contracts import H3Error
from forge_h3.models import read_header


class HeaderErrorTests(unittest.TestCase):
    def test_a_saved_web_page_is_named_as_such(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "minimax_h3_audio_vae_fp32.safetensors"
            path.write_bytes(b"<!doctype html><html><body>Hugging Face</body></html>" * 20)
            with self.assertRaises(H3Error) as caught:
                read_header(path)
            self.assertIn("minimax_h3_audio_vae_fp32.safetensors is a web page", str(caught.exception))

    def test_an_oversized_header_names_the_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "broken.safetensors"
            path.write_bytes((2**40).to_bytes(8, "little") + b"\0" * 64)
            with self.assertRaises(H3Error) as caught:
                read_header(path)
            self.assertIn("broken.safetensors", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
