# Sequential, Semantic & Structural (S3) RAG for Long Passage Retrieval
This project aims to address the lost in the middle issue for long passage retrieval. In particular, a novel encoding for long passage is proposed for effectively capture all of sequential, semantic, and structural information for text chunks.
## Installation
Install from the source. Conda environments are recommended.
```
git clone git@github.com:qihaowang65/s3rag.git
pip install -r requirements.txt
```
Then you can run our code to train and test a model.
## Input Format
The input to our model should be two files.

File 1: It should be a .json file, where each entry should be a question, answer, and ground-truth chunk indices. An example of json file can be found in the dataset folder. You can access them like
```
json_file[idx]['question']
```
File 2: It should be a .txt file, where each line is a text chunk of the supporting document.
## Dataset Preparation
You can create your training and testing dataset using our dataset.py file. 
```
python dataset.py -i [Input Json File] -t [Input TXT File] -o [Output Directory]
```
You will get three output files, which are training dataset, testing dataset, and a graph based on the input text.
## Model Training
You can train your model using our train_model.py file based on the dataset you created.
```
python train_model.py -i [Input Training Folder] --pe-dim 64 --gnn-hidden 128 --gnn-layers 2 -e 500 -b 16
```
Note that, only -i is required.

Structural encodings are now learned by a GraphSAGE GNN. Each node starts with
its existing DPR text embedding (L2-normalized inside the GNN), log degree, and
an isolated-node indicator. Each layer combines a learned self transform with
a learned transform of mean neighbor features, followed by GELU, dropout, a
residual connection, and layer normalization. A learned output projection
produces the structural encoding consumed by S3PE.

Edges are binary and undirected; duplicate edges are merged and explicit
self-loops are omitted because GraphSAGE already transforms the node itself.
Neighborhood aggregation uses sparse matrices. Encodings are recomputed during
every training step, so the existing DPR retrieval loss backpropagates into all
GNN layers. This is joint training with the existing positive query/passage
labels, with no separate self-supervised pretraining stage. No eigendecomposition
or fixed random Fourier mapping is used.

Defaults are output dimension 64, GNN hidden dimension 128, two GNN layers, and
GNN dropout 0.1. Use `--gnn-hidden`, `--gnn-layers`, and `--gnn-dropout` to change
them. `-l` and `--lap` remain aliases for `--pe-dim`. `--learning-rate` controls
the joint optimizer (default 1e-5), and `--seed` sets initialization and shuffle
seeding (default 42). Add `-q` to train the question encoder as before.

GNN weights are shared across nodes and support new graph sizes without a
node-specific embedding table. The text feature width must stay the same.
The GNN is equivariant to node relabeling; the sequential S3PE component still
depends on node order. Different topologies are not guaranteed to have distinct
encodings, and retrieval quality must be evaluated after training.

Training saves weights, model configuration, and the question-encoding setting
in `gnn.pt`, preserving the earlier `without.pt` by default. Use `--checkpoint`
to choose another filename or an absolute path. Old Laplacian and diffusion
checkpoints must be retrained; existing prepared dataset files can be reused.
Use `--device cpu` or `--device cuda:0` to select a device; the default is the
current CUDA device when available, else CPU.
## Model Testing
You can text your model using our test_model.py file based on the dataset you created.
```
python test_model.py -i [Input Testing Folder] -b 16
```
Again, only -i is required.
Testing restores all model options, including `-a`, `-d`, and `-q`, from `gnn.pt`.
Explicit model options must match the saved configuration. Dropout is disabled
and graph encodings are computed once for evaluation. To evaluate a different
graph, place the trained `gnn.pt` alongside its input files or pass the trained
checkpoint's absolute path with `--checkpoint`. For graphs smaller than a
requested retrieval cutoff, evaluation returns all available nodes.

Run the encoder, gradient, and training/evaluation checks with:
```
python -B -m unittest discover -s tests -v
```
## Baseline Comparison
You can run BM-25 and DPR using our bm25.py and dpr.py files. You should install required packages for them by yourself.
```
python bm25.py -i [Input Testing Folder] -t [Text File]
python dpr.py [Input Testing Folder]
```
## References
We collect our dataset from the following books:
* Mayhew, H. (1851). *London Labour and the London Poor*. London: Griffin, Bohn, and Company.
* Gibbon, E. (1776). *The History of the Decline and Fall of the Roman Empire*. London: Strahan and Cadell.
