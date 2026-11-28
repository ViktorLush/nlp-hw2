"""Package the modular notebook and its source, excluding data, weights and run outputs."""
from pathlib import Path
import zipfile

root = Path(__file__).resolve().parents[1]
output = root / 'runs' / 'solution_source.zip'
output.parent.mkdir(parents=True, exist_ok=True)
files = [root / name for name in ('README.md', 'AUDIT.md', 'AGENTS.md', 'requirements.txt', 'pytest.ini', '.gitignore')]
for folder, pattern in (('src','*.py'), ('tests','*.py'), ('configs','*.yaml'), ('notebooks','*.ipynb'), ('scripts','*.py')):
    files.extend(sorted((root / folder).glob(pattern)))
with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:
    for path in files:
        archive.write(path, 'dimasr-mmbert/' + path.relative_to(root).as_posix())
print(output)
