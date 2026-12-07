"""London street network in the extent of Masucci et al. (2009, EPJ B), the source
of Barthelemy (2011) Fig 21: all streets within 28.26 km of the City of London
centroid. Their Ordnance Survey ITN data are not public, so OpenStreetMap is used
(osmnx 'drive' network, simplified: junction-to-junction segments, undirected).

Writes data/london_osm_edges.csv (len_km). Run from this folder:
    python london_osm.py
"""
import osmnx as ox
import pandas as pd

from common import OUT

CENTRE = (51.5155, -0.0922)  # City of London centroid (lat, lon)
RADIUS_M = 28_260

ox.settings.requests_timeout = 600
G = ox.graph_from_point(CENTRE, dist=RADIUS_M, dist_type="bbox", network_type="drive",
                        simplify=True, truncate_by_edge=False)
U = ox.convert.to_undirected(G)
# keep the circle: both end nodes within RADIUS_M of the centre
nodes = ox.convert.graph_to_gdfs(U, edges=False)
d = ox.distance.great_circle(CENTRE[0], CENTRE[1], nodes.y, nodes.x)
U = U.subgraph(nodes.index[d <= RADIUS_M]).copy()
edges = ox.convert.graph_to_gdfs(U, nodes=False)
out = pd.DataFrame({"len_km": edges["length"].values / 1000})
out.to_csv(OUT / "data/london_osm_edges.csv", index=False)
print(f"London OSM: N={U.number_of_nodes():,} E={U.number_of_edges():,} "
      f"mean l={out.len_km.mean() * 1000:.1f} m")
