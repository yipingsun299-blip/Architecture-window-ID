# Architecture-window-ID

Modern Facade Parsing system using SegFormer fine-tuned on the CMP Facade dataset. 

## Features
- Automatic identification of architectural elements (windows, doors, balconies, etc.) from facade images.
- High-resolution color-coded segmentation masks.
- Support for modern building styles.

## Usage
1. Install dependencies:
   ```bash
   pip install torch torchvision transformers pillow matplotlib numpy
   ```
2. Run the parser:
   ```bash
   python facade_parser.py --image path/to/image.jpg --output result.png
   ```

## License
MIT
