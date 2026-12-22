# Data

Unpack the course dataset, `phys555_flies_release.zip`, here so that the folder looks like this:

```
data/
  labels.csv
  images/
    img_000001.jpg
    img_000003.jpg
    ...
```

## images/ and labels.csv

Each image is a full frame from the camera on the lab's dissecting scope, 1440 by 1080 pixels, showing the CO2 pad with one fly on it. `labels.csv` has one row per image.

| Column | Meaning |
|---|---|
| `filename` | image file in `data/images/`. The names are random and carry no information. |
| `sex` | `M` or `F`, known from the pile the fly was taken from |
| `fly_id` | the individual fly. Each fly was photographed once, so this is one-to-one with `filename`; the splitting and scoring code groups by it. |
| `session` | the stretch of work at the microscope that the photo came from. The letters are arbitrary. |

## Rules

- These images belong to the lab. Do not post them or commit them to a public repository. `.gitignore` already excludes them.
- The labels were made by people. People make mistakes. If you find an image you are sure is mislabeled, do not fix it quietly: write it down and tell an instructor.
- On challenge day you will receive a second zip of images with no labels. Unpack it outside `data/`.
