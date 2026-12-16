"""Check the format and coverage of the six figure pairs."""
from pathlib import Path
import sys
from xml.etree import ElementTree

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]/'figures'
for name in ('01_policy','02_outcomes','03_blocks','04_updates','online_progress','same_graph_40'):
    png = (folder/(name+'.png')).read_bytes()
    svg = ElementTree.parse(folder/(name+'.svg')).getroot()
    if png[:8] != bytes.fromhex('89504e470d0a1a0a') or len(png)<1000 or not svg.tag.endswith('svg'):
        raise SystemExit('Invalid figure: ' + name)
print('Six PNG/SVG figure pairs present.')
