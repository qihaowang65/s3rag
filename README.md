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
python train_model.py -i [Input Training Folder with Three Files above] -l [Dimension of LapPE] -e [# of Epoches] -b [Size of Batch] -a [Alpha Coefficient] -d [Hidden Dimension]
```
Note that, only -i is required.
## Model Testing
You can text your model using our test_model.py file based on the dataset you created.
```
python test_model.py -i [Input Testing Folder with Three Files above] -l [Dimension of LapPE] -b [Size of Batch] -a [Alpha Coefficient] -d [Hidden Dimension]
```
Again, only -i is required.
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