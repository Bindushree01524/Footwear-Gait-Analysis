# import matplotlib.pyplot as plt

# k = [5, 10, 15, 20, 25]
# precision = [72, 85, 89.5, 90.1, 90.3]

# plt.plot(k, precision, marker='o')
# plt.xlabel("Number of Retrieved Documents (k)")
# plt.ylabel("Retrieval Precision (%)")
# plt.title("Semantic Retrieval Precision vs k")
# plt.grid(True)
# plt.savefig("retrieval_precision.png")
# plt.show()

# import matplotlib.pyplot as plt
# import geopandas as gpd
# from shapely.geometry import LineString, Point
# import contextily as ctx

# # -----------------------------
# # Common Source and Destination
# # -----------------------------
# source = Point(78.430, 17.390)
# destination = Point(78.465, 17.425)

# # -----------------------------
# # Route 1: Safer (longer, interior streets)
# # -----------------------------
# route_high = LineString([
#     (78.430, 17.390),   # Source
#     (78.425, 17.395),
#     (78.420, 17.400),
#     (78.415, 17.405),
#     (78.465, 17.425)    # Destination
# ])

# # -----------------------------
# # Route 2: High-Risk (shorter, arterial roads)
# # -----------------------------
# route_safe = LineString([
#     (78.430, 17.390),   # Source
#     (78.435, 17.398),
#     (78.445, 17.405),
#     (78.455, 17.415),
#     (78.465, 17.425)    # Destination
# ])

# # -----------------------------
# # High-risk points (on Route 1)
# # -----------------------------
# risk_points = [
#     Point(78.435, 17.398),
#     Point(78.455, 17.415)
# ]

# # -----------------------------
# # GeoDataFrames
# # -----------------------------
# gdf_routes = gpd.GeoDataFrame(
#     {'type': ['Safer Route', 'High Risk Route'],
#      'geometry': [route_high, route_safe]},
#     crs="EPSG:4326"
# )

# gdf_points = gpd.GeoDataFrame(
#     geometry=risk_points,
#     crs="EPSG:4326"
# )

# # Convert to Web Mercator for basemap
# gdf_routes = gdf_routes.to_crs(epsg=3857)
# gdf_points = gdf_points.to_crs(epsg=3857)

# # -----------------------------
# # Plot
# # -----------------------------
# fig, ax = plt.subplots(figsize=(6, 6))

# gdf_routes[gdf_routes['type'] == 'High Risk Route'].plot(
#     ax=ax, linewidth=4, color='red', label='High Risk Route'
# )

# gdf_routes[gdf_routes['type'] == 'Safer Route'].plot(
#     ax=ax, linewidth=4, color='green', label='Safer Route'
# )

# gdf_points.plot(
#     ax=ax, color='black', markersize=60, label='High Risk Segments'
# )

# # Mark source and destination
# gpd.GeoSeries([source], crs="EPSG:4326").to_crs(epsg=3857).plot(
#     ax=ax, color='blue', markersize=80, label='Source'
# )

# gpd.GeoSeries([destination], crs="EPSG:4326").to_crs(epsg=3857).plot(
#     ax=ax, color='purple', markersize=80, label='Destination'
# )

# # Add OpenStreetMap background
# ctx.add_basemap(
#     ax,
#     source=ctx.providers.OpenStreetMap.Mapnik,
#     zoom=13
# )

# ax.set_axis_off()
# ax.legend()
# ax.set_title("Safety-Aware Pedestrian Route Visualization")

# plt.savefig("route_visualization.png", dpi=300, bbox_inches='tight')
# plt.show()



import matplotlib.pyplot as plt

# Example data (replace with your real values)
candidates = ["John Doe", "Jane Smith", "Bob Johnson", "Alice Brown", "Charlie Davis"]
scores = [85, 78, 65, 52, 45]

plt.figure()
plt.barh(candidates, scores)
plt.xlabel("Match Score")
plt.ylabel("Candidate")
plt.title("Job-wise Candidate Ranking for Senior Software Engineer")
plt.gca().invert_yaxis()  # highest score on top
plt.tight_layout()
plt.show()

