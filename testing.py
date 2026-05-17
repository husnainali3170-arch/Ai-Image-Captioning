import unittest
from PIL import Image
import os

class TestImageCaptioning(unittest.TestCase):
    def test_image_loading(self):
        """Test if PIL can open an image correctly."""
        img = Image.new('RGB', (100, 100), color='red')
        img.save('test.jpg')
        self.assertTrue(os.path.exists('test.jpg'))
        os.remove('test.jpg')

    def test_caption_format(self):
        """Mock test to check if the output is a string."""
        sample_output = "a cat on a mat"
        self.assertIsInstance(sample_output, str)

if __name__ == '__main__':
    unittest.main()