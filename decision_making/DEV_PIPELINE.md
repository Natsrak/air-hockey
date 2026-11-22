# Pipeline for Development of New Models 
## Explaining the Different Folders in the decision_making folder 
blender -> old stuff. Was utilized for making physics sim 



cluster -> Codex written for submitting jobs to the Duke Computing Cluster. Each submitted job is the job and the set of hyperparameters. Do not know exactly what file is doing this. Request around 8 CPUs / job. Interfacing through asking Codex. These are scripts for setting up and submitting jobs. Code to control the nodes that are happening on the cluster. Does not need to be touched. 
Access cluster: ssh [netid]@login.cs.duke.edu (Replace [netid] with your NetID)
Sign-in with Duke password and multi-factor authentication (MFA)
Anything you want to store on the cluster: use xtmp folder
```bash
$ /usr/project/xtmp/kdb98 # where models currently stored. 
```
If you want to save something, save on your personal folder. This is done through scp terminal command (secure copy protocol)
FILL IN SCP Command 

rl -> this is mostly where you will be working. configs folder gives configuration file for training environments (json file)

hardware -> for uploading to hardware 

models -> storing models (sorted in good/bad folders). This is sorted manually. Visualize in simulation 

visualization -> for visualzing the models in MuJoCo. To see the visulatization, contained in the README. You can test different shots according the README


physics -> air_hockey.xml file specifies the geometry/physics of the table. 

tests -> Codex generated test cases for testing the code written. Not necessary to really know about. 




### Training a Model
In a new Codex chat (or existing). Plan mode is useful here. Please ask any questions you may have. Provide as much context for the plan as possible. 

### Creating a Simulation 

###
## Exporting a New Model 

- Convert to npz 
- Transfer to Jetson 

## Running a New Model on Jetson 
