# SPAGNet: object detection on event-camera data with a graph neural network

Event cameras do not record frames. Each pixel reports a change in brightness the moment it happens, as an event `(x, y, time, polarity)`. Most detectors first turn these events back into images and run a CNN on them. I wanted to try the other way: keep the events as a graph and let a graph neural network work on them directly.

I built this detector on my own during my master's at Technische Hochschule Ingolstadt, on the Prophesee GEN1 automotive dataset (cars and pedestrians).

![SPAGNet architecture](fig4_architecture.png)

## How it works

1. **Graph:** every event becomes a node, neighbouring events in space and time are connected by edges. Preprocessing follows AEGNN.
2. **GNN backbone:** three GATv2 layers (4 attention heads, hidden size 128, residual connections, LayerNorm) learn features on the irregular graph.
3. **Back to a grid:** the node features are scattered onto 2D feature maps at stride 8 and stride 16. This GNN + CNN hybrid follows DAGR.
4. **Detection:** a small CNN head per scale predicts boxes, objectness and classes. YOLO-style loss, then non-maximum suppression.

My own parts are the GATv2 backbone, the adaptive event buffer, the loss with label smoothing, the full training pipeline and a live visualisation of detections on recorded event files.

## The main problem: GPU memory

Some event graphs have around 800,000 edges. Three attention layers over a graph that size do not fit into GPU memory. I cap each graph at 50,000 edges with reproducible edge subsampling and train with batch size 4.

That is a trade-off I had to make, not a free win: fewer edges means less memory and faster training, but the model also sees less of the scene.

## Result: the model does not generalise yet

![Training vs. validation loss](loss_curve.png)

Training loss falls from about 1.75 to 1.0. Validation loss is lowest after the first epoch and then rises from about 2.0 to 2.8. The model overfits. It learns the training scenes instead of what a car or a pedestrian looks like as events, and mAP stays low.

My reading of why:
- The loss is not yet right for this setup. Getting a detection loss to work on sparse, projected graph features is harder than on normal images.
- Subsampling to 50k edges throws away information, maybe the information the model would need to generalise.
- The model has many parameters compared to how varied the GEN1 scenes are.

## What I learned

- Architecture and hardware limits cannot be planned separately. Graph size, hidden size and batch size decided what was trainable at all.
- A training curve that goes down means nothing without the validation curve next to it.
- Next I want to measure inference speed against a frame-based YOLO baseline, and test whether a smaller model or smarter edge selection reduces the overfitting.

## Files

| File | Content |
|---|---|
| `gen1_gnn_detector.py` | Model, detection heads, loss |
| `gen1_dataset.py` | GEN1 loading and graph construction |
| `train.py` | Training and validation loop (AdamW, warmup + cosine schedule, gradient clipping, checkpoints, TensorBoard / W&B) |
| `config.yaml` | Hyperparameters |

## Run it

Python 3.10, PyTorch 2.1, CUDA 11.8, PyTorch Geometric.

```bash
pip install -r requirements.txt
python train.py --data data --config config.yaml --output runs/
tensorboard --logdir runs/
```

The GEN1 dataset is not included. Download it from Prophesee and run the AEGNN preprocessing first, so that `data/train`, `data/val` and `data/processed` exist.

## Built on

- AEGNN (Schaefer et al., CVPR 2022): event preprocessing and graph construction
- DAGR (Gehrig & Scaramuzza, Nature 2024): GNN + CNN detection design
- Prophesee GEN1 automotive detection dataset
