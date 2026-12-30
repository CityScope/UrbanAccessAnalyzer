---
title: UrbanAccessAnalyzer
headline: "What can each street reach?"
lead: "Access from every street and H3 cell to schools, stops, parks or any OpenStreetMap feature."
start: getting-started/installation/
examples: examples/walkability_map/
map: examples/walkability_result.html
art: "Streets within 5, 10 and 15 minutes on foot of Central Square"
steps:
  - title: Area
    text: "A place name or a file."
    code: "AreaOfInterest"
  - title: Streets
    text: "Walk, bike or drive network from an .osm.pbf."
    code: "StreetNetwork"
  - title: Places
    text: "From OpenStreetMap or your own table."
    code: "PointsOfInterest"
  - title: Access
    text: "Best place within each distance step."
    code: "AccessibilityAnalyzer"
install: |
  pip install "urbanaccessanalyzer @ git+https://github.com/CityScope/UrbanAccessAnalyzer.git"
usage: |
  from UrbanAccessAnalyzer import api
  
  analyzer = api.AccessibilityAnalyzer(network, places)
  nodes, edges = analyzer.run([400, 800, 1200], poi_score_col=None)
---
