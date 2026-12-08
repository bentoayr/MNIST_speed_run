# Bento's MNIST speed run: 99.718 % in 352.4 ms, or 99.640 % in 193.9 ms, on a Colab T4

This notebook trains a small convolutional network on the 60,000 MNIST train images and tests it on the 10,000 test images, on one GPU, and measures the total time of training plus testing. It is made for a Google Colab runtime with a T4 GPU, in the plainest PyTorch we could make fast (`nn` layers, autograd, `torch.optim.Adam`, `OneCycleLR`, `torch.compile`, CUDA graphs): 123 lines of code.

On a Google Colab T4 it printed (mean of 30 runs after one warm-up run, ± the standard error of the mean):

| Settings | Test | Accuracy | Run-time |
|---|---|---|---|
| the 99.70% mode, 420 training steps (sections 1 to 11) | second look for unsure images (GAP = 0.5) | 99.718 +- 0.005 % | 352.4 +- 0.6 ms |
| the 99.70% mode, 420 training steps (sections 1 to 11) | one look per image (GAP = 0) | 99.637 +- 0.007 % | 347.1 +- 0.8 ms |
| the fast mode, 195 training steps (two lines of settings changed, section 12) | second look for unsure images (GAP = 0.5) | 99.640 +- 0.006 % | 193.9 +- 0.5 ms |
| the fast mode, 195 training steps (two lines of settings changed, section 12) | one look per image (GAP = 0) | 99.516 +- 0.007 % | 186.8 +- 0.4 ms |
| the original code, [https://github.com/tuomaso/train_mnist_fast] | one look per image | 98.969 +- 0.058 % | 623 +- 8.43 ms |

The GAP = 0 rows come from a second execution of this same notebook with `GAP = 0` in section 1. The last row is the original code on a Colab T4, not measured by this notebook.

# The code was developed under the following rules

| | Rule | Where to check it in this notebook |
|---|---|---|
| 1 | The accuracy is measured on all 10,000 test images. | `one_timed_run` (section 9) compares the predictions of all 10,000 test images with their labels. |
| 2 | Everything that is done to the data counts in the time, with three exceptions that stay outside the clock: loading the data, moving it to the GPU, and normalising it. | `load` (section 2) is the only work outside the clock. The thinned second channel, the blank border, the half precision, the windows and every choice of images happen inside `train` or `predict`, which run inside the clock (section 9). |
| 3 | The time is the total time of training plus testing. A reported number is the mean of 30 runs, after one warm-up run that is not counted. | Section 9 shows where the clock starts and stops; sections 11 and 12 each do the warm-up run and the 30 runs. |
| 4 | With fixed settings, the test set never decides anything and never changes a weight. | `train` (section 7) receives only the train images and labels. `predict` (section 8) receives only images and runs under `torch.no_grad()`. The test labels are used only to count the correct predictions. |
| 5 | No pre-training. The initial weights are random and fresh in every run. | At its start, inside every run, `train` calls every layer's `reset_parameters()` and sets Adam's state to zero. No random seed is set anywhere. |
| 6 | The method must work with a single test image: nothing may be based on several test images at once. | `predict` (section 8) treats every image on its own; the text above it explains why. |
| 7 | A table built before the clock must come from a formula with a handful of settings. | There is no table built before the clock. The learning rate of each step comes from `OneCycleLR` inside the clock; the order of the images and the hard images are chosen inside the clock. |
| 8 | Only the 60,000 train images are trained on. | `train` receives `train_x` and `train_y` only. |
| 9 | Compiling (`torch.compile`) and cuDNN's choice of methods happen only once per set of settings, on zeros, before the first clock; nothing is compiled inside a clock; each run records its own CUDA graphs; no "reduce-overhead" mode. | Sections 10 and 12 compile on zeros and then switch cuDNN's benchmark off. Sections 11 and 12 count the compilations inside the clocks (each must print 0). `train` records its CUDA graphs in every run (section 7). |

## This solution next to the original solution

The original is the notebook [https://github.com/tuomaso/train_mnist_fast].

| | Original | This notebook (the 99.70% mode) |
|---|---|---|
| Network | convolution 5x5, 24 channels, max-pooling 2x2; convolution 3x3, 32 channels, max-pooling 2x2; linear 800 to 256; linear 256 to 10 | a window of 26x26 pixels of two input channels (the image, and the image with its strokes thinned half-way); convolution 4x4 with stride 2, 32 channels (to 12x12); convolution 5x5 with stride 2, 64 channels (to 4x4); linear 1024 to 256; linear 256 to 10; during training only, an auxiliary output layer (linear 1024 to 10) |
| Activation | ReLU | GELU |
| Precision | 32-bit | the network computes in 16-bit (`torch.autocast`); the weights, Adam and the loss stay in 32-bit |
| Batch size | 256 | 576 (the screened steps of the first pass read 808 images and train on 202) |
| Passes over the train images | 1 pass | 1 pass over all images (20 plain steps, then 60 screened steps), then 340 steps on the hard images only: 420 steps in all |
| Optimizer and learning rate | `torch.optim.Adam`, `OneCycleLR` | `torch.optim.Adam` (betas 0.8 and 0.95), `OneCycleLR` with straight lines: up to 0.0135 during the first 25% of the steps, then down to almost zero |
| Loss | cross-entropy | cross-entropy with label smoothing 0.3, plus 0.3 times the same loss of the auxiliary output layer |
| Images trained on after the first pass | none | the hard images: from each group of 500 images read together in the first pass, the 100 with the largest loss (12,000 images); halfway through, all train images are read again and the hard images are chosen again |
| Augmentation | none | in the hard steps, every image goes through its own random window, shifted by up to 1 pixel |
| Test | one look | one look; an image whose own top-two probability gap is below 0.5 gets 12 more looks through shifted windows (`GAP = 0`: one look) |
