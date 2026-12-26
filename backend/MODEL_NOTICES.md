# Third-party re-identification models

Vision uses two optional CPU ONNX appearance models, downloaded lazily and cached under the persistent VISION_DATA_DIR/models directory. Downloads are checked against the published byte size and SHA-384 checksum before loading.

| Model | Use | Input | Embedding | Model licence |
|---|---|---|---|---|
| Open Model Zoo vehicle-reid-0001 (OSNet-AIN) | Car appearance model, used cautiously as a feature extractor for cars, buses and trucks | BGR, NCHW, 208×208 | 512 floats | MIT |
| Open Model Zoo person-reidentification-retail-0287 | People | BGR, NCHW, 256×128 | 256 floats | Apache-2.0 |

The models compare visual appearance inside one video. The vehicle model was evaluated on car imagery, not specifically on buses or trucks, so its use for those classes is an additional visual cue rather than a validated vehicle subtype classifier. Their published benchmark scores are not a guarantee of accuracy on Vision footage. Small, blurry, distant, poorly lit or heavily occluded objects may not have reliable appearance embeddings. In those cases Vision uses stricter trajectory and colour evidence; colour alone is not sufficient to merge a long-gap identity.

Sources:
- Vehicle model card: https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/public/vehicle-reid-0001/README.md
- Vehicle model metadata and pinned checksum: https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/public/vehicle-reid-0001/model.yml
- Person model card: https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/intel/person-reidentification-retail-0287/README.md
- Person model metadata and pinned checksum: https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/intel/person-reidentification-retail-0287/model.yml
