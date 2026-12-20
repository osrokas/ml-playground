import os
from src.ml.knn import KNN
import numpy as np
import pandas as pd
import plotly.express as px

point1 = np.array([0, 0])
point2 = np.array([1, 2])
point3 = np.array([1, 1])
point4 = np.array([2, 3])
point5 = np.array([5, 6])
point6 = np.array([7, 8])
point7 = np.array([7, 7])
point8 = np.array([7, 6])

data = [point1, point2, point3, point4, point5, point6, point7, point8]
labels = ['A', 'A', 'A', 'A', 'B', 'B', 'B', 'B']

df = pd.DataFrame(data=data, columns=['x', 'y'])
df['label'] = labels
df['color'] = labels

# Plot of the original data only, embedded in the mkdocs page
data_fig = px.scatter(df, x="x", y="y", color="label")
data_fig.update_traces(marker=dict(size=10))
os.makedirs("docs/assets", exist_ok=True)
data_fig.write_html("docs/assets/knn_data.html", include_plotlyjs="cdn")

new_point = np.array([0, 1])
new_row = pd.DataFrame(
    {"x": [new_point[0]], "y": [new_point[1]], "label": "new", "color": "None"}
)

df_ = pd.concat([df, new_row], ignore_index=True)

# Plot of the original data only, embedded in the mkdocs page
data_fig = px.scatter(df_, x="x", y="y", color="label")
data_fig.update_traces(marker=dict(size=10))
os.makedirs("docs/assets", exist_ok=True)
data_fig.write_html("docs/assets/knn_data_new_point.html", include_plotlyjs="cdn")


knn_classifier = KNN(3, data, labels)

new_point = np.array([0, 1])
predicted = knn_classifier.predict(new_point)

print(predicted)

new_row = pd.DataFrame(
    {"x": [new_point[0]], "y": [new_point[1]], "label": "new", "color": [predicted]}
)



df = pd.concat([df, new_row], ignore_index=True)

fig = px.scatter(
    df,
    x="x",
    y="y",
    color="label",        # different color per label
    hover_name="color",   # label shown on hover
    title="X vs Y by label",
    text="color"
)
fig.update_traces(marker=dict(size=10), textposition="top center")
fig.write_html("knn.html", auto_open=True)