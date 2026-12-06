# Dataset provenance and local layout

The original industrial benchmark uses the V5 dataset layout with YOLO classes `0 big_coal` and `1 foreign_object`. The real test split has 147 images, 106 big-coal boxes and three foreign-object boxes, as reported in the project records. Keep the original split and annotations for replication.

Store each dataset under its own root. Inside the real root, use `train/images`, `valid/images`, `test/images`, and the corresponding `labels` directories. Inside the challenge root, use `images` and `labels`. YOLO labels use normalized center coordinates and dimensions. Match each label's stem to its image. The manifest uses the planned naming convention `Shayan_0001` through `Shayan_0006` and maps these IDs to the original challenge IDs. It records provenance without exposing industrial filenames.

The six challenge images are AI-generated. Gemini is explicitly identifiable in the recorded source filenames for two images. Per-image generator versions, prompts and source details for the other images are unavailable. The project owner approved six foreign-object boxes in the project chat. Only those objects were annotated for the challenge. The provided evaluation filters to class 1.

The earlier perceptual-hash audit found the nearest V5 match for each image in the training split. Its distances are recorded in the manifest. Three images shared the same nearest training example. Treat the results as exploratory because of the sample size and visual dependence.
