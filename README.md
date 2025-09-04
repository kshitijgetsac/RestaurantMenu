# Restaurant Menu Extractor

A powerful AI-powered tool that extracts menu data from PDFs, images, and URLs, converting them into structured CSV formats suitable for restaurant POS systems and databases.

## Features

- **Multi-format Input Support**: PDFs, images (JPG, PNG), and web URLs
- **AI-Powered Extraction**: Uses OpenAI's vision and text models for accurate parsing
- **Custom CSV Output**: Generates structured data in restaurant industry standard format
- **Image Tiling**: Handles large menu images by breaking them into overlapping tiles
- **Web Scraping**: Extracts menu data from restaurant websites using Playwright
- **Multiple Export Options**: Individual tables and combined format downloads

## Output Format

The tool generates three structured CSV tables:

### 1. Categories Table

| Column        | Description                 |
| ------------- | --------------------------- |
| Category Nid  | Unique category identifier  |
| Category Name | Name of the menu category   |
| Category Desc | Description of the category |

### 2. Items Table

| Column     | Description            |
| ---------- | ---------------------- |
| Item Nid   | Unique item identifier |
| Item Name  | Name of the menu item  |
| Item Price | Base price of the item |
| Item Desc  | Detailed description   |
| Item Image | Image file identifier  |

### 3. Variants Table

| Column        | Description                            |
| ------------- | -------------------------------------- |
| Item Nid      | Reference to parent item               |
| Item Name     | Name of the menu item                  |
| Variant Nid   | Unique variant identifier              |
| Variant Name  | Size/variant name (Small, Large, etc.) |
| Variant Price | Price for this variant                 |

## Installation

### Prerequisites

- Python 3.8+
- OpenAI API key

### Dependencies

Install the required packages:

```bash
pip install streamlit openai python-dotenv pandas pillow pdfplumber pdf2image beautifulsoup4 playwright
```

Install Playwright browsers:

```bash
playwright install chromium
```

### Environment Setup

1. Create a `.env` file in the project root:

```env
OPEN_AI_KEY=your_openai_api_key_here
```

2. Get your OpenAI API key from [OpenAI Platform](https://platform.openai.com/api-keys)

## Project Structure

```
restaurant-menu-extractor/
├── main.py                 # Main Streamlit application
├── parser_utils.py         # Core parsing utilities
├── .env                    # Environment variables
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## Usage

### Running the Application

1. Start the Streamlit app:

```bash
streamlit run main.py
```

2. Open your browser to `http://localhost:8501`

### Using the Tool

#### Option 1: Upload a File

- Click "Upload a menu PDF or image"
- Select your menu file (PDF, JPG, JPEG, PNG)
- Wait for AI processing
- Download the structured CSV files

#### Option 2: Use a URL

- Enter a restaurant website URL in the text input
- The tool will scrape and extract menu data
- Download the results

### Configuration Options

- **Use o4-mini for PDF text**: Faster processing for text-based PDFs
- **Force PDF vision**: Skip text extraction and use vision processing
- **Use tiling for vision**: Break large images into tiles for better accuracy
- **Custom Prompt**: Modify the AI prompt for specific requirements

## AI Models

The tool uses OpenAI's latest models:

- **Vision Tasks**: `o4-mini` - Optimized for image analysis
- **Text Tasks**: `gpt-4o` or `o4-mini` - Configurable based on needs
- **Reasoning**: Low effort mode for faster processing

## Advanced Features

### Image Tiling

For large menu images, the tool automatically:

- Splits images into 1200px tiles with 100px overlap
- Processes each tile independently
- Merges results while removing duplicates

### PDF Processing

Dual approach for maximum accuracy:

1. **Text Extraction**: Fast processing using pdfplumber
2. **Vision Fallback**: OCR using AI vision models when text extraction fails

### Web Scraping

- Uses Playwright for JavaScript-heavy restaurant websites
- Filters content to focus on menu-relevant text
- Handles dynamic content loading

## Troubleshooting

### Common Issues

1. **Missing API Key**

   - Ensure `.env` file exists with valid `OPEN_AI_KEY`
   - Check API key has sufficient credits

2. **PDF Processing Fails**

   - Try enabling "Force PDF vision"
   - Check if PDF has selectable text or is image-based

3. **Large Images Timeout**

   - Enable "Use tiling for vision"
   - Reduce image size before upload

4. **Website Scraping Fails**
   - Some sites block automated access
   - Try downloading the menu as PDF instead

### Performance Tips

- Use o4-mini for faster processing on simple menus
- Enable tiling for menus larger than 2000x2000 pixels
- For text-heavy PDFs, disable vision processing

## Output Examples

### Sample Categories CSV

```csv
Category Nid,Category Name,Category Desc
100,Pizza,Description of Pizza
101,Appetizers,Description of Appetizers
102,Beverages,Description of Beverages
```

### Sample Items CSV

```csv
Item Nid,Item Name,Item Price,Item Desc,Item Image
100,Margherita Pizza,405.00000,Classic pizza with tomato sauce and mozzarella,14571842
101,Caesar Salad,12.50000,Fresh romaine with parmesan and croutons,14571842
```

### Sample Variants CSV

```csv
Item Nid,Item Name,Variant Nid,Variant Name,Variant Price
100,Margherita Pizza,0,Small (12 inch),405.00000
100,Margherita Pizza,1,Large (16 inch),525.00000
101,Caesar Salad,2,Regular,12.50000
```

## API Usage

The tool uses OpenAI's API with the following approximate costs:

- **Vision processing**: ~$0.01-0.03 per image
- **Text processing**: ~$0.001-0.01 per menu
- **Large PDFs**: May require multiple API calls

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Support

For issues and questions:

- Check the troubleshooting section
- Review OpenAI API documentation
- Create an issue in the repository

## Changelog

### v1.0.0

- Initial release with PDF, image, and URL support
- Custom CSV format output
- AI-powered extraction using OpenAI models
- Streamlit web interface

---

**Note**: This tool requires an active OpenAI API subscription. Processing costs vary based on menu complexity and file size.
