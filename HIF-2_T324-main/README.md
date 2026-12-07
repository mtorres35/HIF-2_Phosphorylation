# Pavlova_ML

The code is adapted from the following resources: https://workshop2023.qbios.gatech.edu/material/

All of the code is adapted from the approach described by Pavlova et al, 2021: https://doi.org/10.1021/acs.jpclett.1c01494

Please ensure conda is downloaded: https://docs.conda.io/en/latest/ <br><br>
Create a conda environment using the provided environment.yml file using: ```conda env create -f environment.yml ```<br><br>
Then activate the newly created PAVLOVA_ML conda environment: ```conda activate PAVLOVA_ML ```<br><br>
The following command runs the Pavlova_ML.py script adapted for interface 1 in HIF-2: ```python Pavlova_ML.py ```<br><br>

The Data folder contains the first 500 frames from the total 5,000 frames sampled from each of 5 holo/holo-p replicates (for ease of running). 

The output of the Pavlova_ML.py script is 6 files: 3 ML models x 2 domains involved in the interface. Each file contains a residue number and the importance score. 
