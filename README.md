# Introduction-to-Computer-Vision

## Repository structure

- **Code:** The code of all assignment is in the folder
  (`Assignments/` or in `Assignment_cnn_brain_tumor/`).
- **Final results:** The final result of each assignment is in the root folder
  as a single PNG, Markdown (`.md`) or PDF file, for example
  `KNN_results.md`, `LinearClassification_results.md` and `cnn_results.pdf`.
- **Result plot folders:** If a result file contains several plots, these plots
  are also stored in a separate folder (`KNN_results_plots/`,
  `LinearClassification_results_plots/`). These folders contain only the plots
  that appear in the corresponding final `.md` or `.pdf` file.



### Installs:
pip install numpy opencv-python matplotlib scikit-image scikit-learn pillow


### How to run:
Run from the project root folder:

'python Assignments/<name_of_script>.py'


### Notes:
- Scripts that show plots open plot windows, close a window to let the script continue.
- `KNN.py` opens no windows. It writes its report to `KNN_results.md` (tables and plots in one file). 
- Result images are saved in the folder you run the script from.
- Images are in `Images/` and the CIFAR-10 dataset is in `cifar-10/`, so no extra downloads are needed.
