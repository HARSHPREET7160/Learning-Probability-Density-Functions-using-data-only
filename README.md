# Learning-Probability-Density-Functions-using-data-

# Learning Probability Density Functions Using Data Only

## 📌 Project Description

This project focuses on learning an unknown probability density function (PDF) directly from data using a **Generative Adversarial Network (GAN)**.

The dataset consists of atmospheric NO₂ (Nitrogen Dioxide) concentration values. A nonlinear transformation parameterized by the university roll number is applied to the original feature, and a GAN is trained to learn the underlying probability distribution of the transformed variable without assuming any analytical form.

The key objective is to approximate the probability density purely from data samples.

---

## 📊 Dataset Information

- **Feature Used:** NO₂ concentration (x)
- **Dataset Source:**  
  https://www.kaggle.com/datasets/shrutibhargava94/india-air-quality-data
- **Input Variable:** x (NO₂ concentration)

---

## 🎯 Objective

To learn the probability density function of a transformed random variable using a Generative Adversarial Network, without assuming any parametric distribution such as Gaussian or exponential.

---

## ⚙️ Methodology

### Step 1: Nonlinear Data Transformation

Each value of NO₂ concentration \( x \) is transformed into a new variable \( z \) using:

\[
z = Tr(x) = x + a_r \sin(b_r x)
\]

Where:

- \( a_r = 0.5 \times (r \mod 7) \)
- \( b_r = 0.3 \times ((r \mod 5) + 1) \)
- \( r \) = University Roll Number
- `mod` denotes remainder operation

This transformation introduces controlled nonlinear oscillations into the dataset.

---

### Step 2: PDF Estimation Using GAN

The transformed variable \( z \) is treated as being sampled from an unknown distribution.

A Generative Adversarial Network (GAN) is designed and trained with:

#### Generator (G)
- Takes random noise sampled from \( N(0,1) \)
- Produces synthetic samples \( z_f \)

#### Discriminator (D)
- Receives:
  - Real samples: \( z \)
  - Fake samples: \( z_f = G(noise) \)
- Learns to distinguish real from generated samples

The GAN is trained adversarially so that the generator learns to produce samples that match the true data distribution.

Important:
- No parametric PDF assumption is made.
- The distribution is learned purely from data samples.

---

### Step 3: PDF Approximation from Generator Samples

After GAN training:

1. A large number of synthetic samples \( z_f \) are generated.
2. The probability density \( \hat{p}(z) \) is estimated using:
   - Histogram Density Estimation, or
   - Kernel Density Estimation (KDE)

This provides an empirical approximation of the learned probability density function.

---

## 🧠 GAN Architecture

### Generator
- Input: Random noise vector from Normal distribution
- Fully connected dense layers
- Nonlinear activations (LeakyReLU)
- Output: Single scalar value representing generated \( z_f \)

### Discriminator
- Input: Scalar \( z \)
- Fully connected dense layers
- Binary output using Sigmoid activation
- Classifies real vs fake samples

Loss Function:
- Binary Cross Entropy
- Standard minimax GAN training objective

---

## 📈 Results and Observations

- The GAN successfully learns the underlying distribution of the transformed variable.
- Generated samples approximate the real data distribution.
- Kernel Density Estimation confirms similarity between real and generated densities.
- Training stability depends on learning rate and batch size.
- Mode coverage improves with sufficient training epochs.

---

## 📦 What This Project Demonstrates

- Learning probability density functions directly from samples.
- Distribution modeling without analytical assumptions.
- Practical application of GANs in statistical modeling.
- Implicit density estimation using generative models.

---

## 📂 Submission Includes

- Transformation parameters \( a_r \), \( b_r \)
- GAN architecture description
- Training loss curves
- PDF plot from GAN-generated samples
- Observations on:
  - Mode coverage
  - Training stability
  - Quality of generated distribution

---

## 🔚 Conclusion

This project demonstrates how generative models can be used to approximate unknown probability density functions directly from data.

By combining nonlinear transformation and adversarial learning, the model captures complex distributional behavior without requiring explicit mathematical assumptions about the underlying distribution.

The approach highlights the power of deep learning in data-driven statistical modeling.
