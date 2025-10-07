# Documentation for torch_fft_package

This directory contains documentation for the torch_fft_package.

## Structure

- `api_reference.md`: Detailed API documentation
- `examples/`: Example scripts and notebooks
- `tutorials/`: Step-by-step tutorials
- `development.md`: Development guidelines

## Building Documentation

To build the HTML documentation using Sphinx:

```bash
# Install documentation dependencies
pip install -e .[docs]

# Build documentation
cd docs
make html

# View documentation
open _build/html/index.html
```

## Contributing to Documentation

- Use clear, concise language
- Include code examples for all functions
- Add docstrings to all public functions and classes
- Keep examples simple but meaningful
- Update documentation when adding new features

## Documentation Standards

- Follow Google-style docstrings
- Include type hints in function signatures
- Provide examples for complex functions
- Document all parameters and return values
- Include version information for new features
