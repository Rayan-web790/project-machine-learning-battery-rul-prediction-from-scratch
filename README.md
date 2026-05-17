# 🔋 Battery Remaining Useful Life (RUL) Prediction
### A Pure Mathematical Machine Learning Implementation from Scratch

> [!NOTE]  
> **Authors & Researchers:** Riyad Elbouchikhi, Elyounassi Rayan, Elahyane Ismail  
> **Target System:** Lithium-ion Battery Remaining Useful Life (RUL) Prognostics  
> **Development Paradigm:** Matrix Programming & Optimization from Scratch (Zero high-level framework dependencies like Scikit-Learn).

---

## 1. Executive Summary

This project implements a highly sophisticated, end-to-end Machine Learning pipeline to predict the **Remaining Useful Life (RUL)** of lithium-ion batteries. Rather than relying on standard black-box libraries (such as Scikit-Learn) for processing, dimensionality reduction, imputation, scaling, and training, this codebase implements every algorithm **from first mathematical principles** using raw tensor manipulations in NumPy and PyTorch.

By leveraging advanced spectral manifold analysis, custom spatial distance imputation, statistical outlier capping, and custom optimization algorithms (Ordinary Least Squares, Batch Gradient Descent, and Stochastic Gradient Descent), this system achieves state-of-the-art predictive performance, validated using a novel composite scoring function named the **BaryMetric**.

---

## 2. System Architecture & Pipeline Flow

The entire processing and predictive engine is structured as a sequential pipeline, ensuring data integrity, mathematical rigor, and reproducible evaluation:

```mermaid
graph TD
    A["Raw Data (Battery_RUL.csv)<br>15,064 Rows, 9 Features"] --> B["Mathematical Renaming<br>x₁ to x₈, y"]
    B --> C["Missing Value Simulation<br>Inject 20% NaN Sensor Failures"]
    C --> D["Spectral Manifold Analysis<br>Eigen Decomposition (np.linalg.eigh)"]
    D --> E["KNN Imputer from Scratch<br>Spatial Euclidean Imputation"]
    E --> F["Outlier Capping from Scratch<br>Interquartile Range (IQR) Boundary Capping"]
    F --> G["Data Scaling & Normalization<br>Z-Score & MinMax Normalization"]
    G --> H["Data Splitting<br>Train / Validation / Test Splits"]
    H --> I1["Model 1: Normal Equation (OLS)"]
    H --> I2["Model 2: Batch Gradient Descent"]
    H --> I3["Model 3: Stochastic Gradient Descent"]
    I1 --> J["Performance Evaluation<br>MAE, RMSE, R² & Custom BaryMetric"]
    I2 --> J
    I3 --> J
    J --> K["Bias-Variance Diagnosis<br>Overfitting & Convergence Plots"]
```

---

## 3. Mathematical Foundations & Implementation Details

### 3.1. Spectral Manifold Analysis (Dimensionality Selection)
Before performing imputation, the system analyzes the variance structure of the feature space using **Principal Component Analysis (PCA) / Spectral Manifold Analysis** from scratch. 
1. **Centering the Data Matrix:**
   $$H = I_n - \frac{1}{n} \mathbf{1}_n \mathbf{1}_n^T$$
   $$X_{centered} = H X$$
2. **Covariance Matrix Calculation:**
   $$\Sigma = \frac{1}{n} X_{centered}^T X_{centered}$$
3. **Eigen Decomposition:**
   $$\Sigma V = \Lambda V$$
   Using PyTorch or NumPy's `linalg.eigh`, the eigenvalues $\lambda_i$ and eigenvectors $v_i$ are computed. The system dynamically determines the optimal $K$-dimension such that the cumulative explained variance meets a **$\ge 95\%$ energy threshold**:
   $$\text{Energy Ratio}(K) = \frac{\sum_{i=1}^K \lambda_i}{\sum_{j=1}^D \lambda_j} \ge 0.95$$

### 3.2. Spatial K-Nearest Neighbors (KNN) Imputer
When sensor failures occur, missing values ($\text{NaN}$) are simulated at a high rate ($20\%$). To reconstruct the dataset without introducing bias:
* **Distance Metric:** For any incomplete sample $u$ and complete sample $v$, a custom spatial Euclidean distance is calculated across the non-missing dimensions:
  $$d(u, v) = \sqrt{\sum_{i \in \text{Observed}} (u_i - v_i)^2}$$
* **Imputation:** The imputer identifies the $K$ nearest neighbors and replaces the missing attribute in $u$ with the mean of the observed values of those neighbors:
  $$\hat{u}_j = \frac{1}{K} \sum_{k=1}^K v_{k, j}$$

### 3.3. Outlier Handling via IQR Capping
Extreme sensor readings are capped using a robust statistical boundary calculated via the Interquartile Range (IQR) method:
1. **Quartile Computation:** Find the 25th percentile ($Q_1$) and 75th percentile ($Q_3$) for each feature.
2. **IQR Determination:**
   $$\text{IQR} = Q_3 - Q_1$$
3. **Boundary Capping:** Capping limits are defined as:
   $$\text{Lower Limit} = Q_1 - 1.5 \times \text{IQR}$$
   $$\text{Upper Limit} = Q_3 + 1.5 \times \text{IQR}$$
   Any value exceeding these boundaries is clipped to the upper or lower limit, preventing gradient explosion during training.

### 3.4. Custom Linear Regression Engines
Three distinct mathematical optimization models are built to resolve the regression parameters $\theta \in \mathbb{R}^{D+1}$:

#### 1. Ordinary Least Squares (OLS) / Normal Equation
The exact analytical solution that minimizes the residual sum of squares is computed directly:
$$\theta = (X^T X)^{-1} X^T Y$$
To handle potential collinearity (rank-deficient matrices), the system computes the Moore-Penrose pseudoinverse using singular value decomposition:
$$\theta = X^{\dagger} Y$$

#### 2. Batch Gradient Descent (BGD)
A custom gradient descent optimizer updates the weight vector iteratively over the entire training set:
* **Cost Function:**
  $$J(\theta) = \frac{1}{2n} \sum_{i=1}^n (h_\theta(x^{(i)}) - y^{(i)})^2$$
* **Weight Update:**
  $$\theta \leftarrow \theta - \alpha \nabla_\theta J(\theta) \implies \theta \leftarrow \theta - \frac{\alpha}{n} X^T (X \theta - Y)$$
  *Where $\alpha$ represents the learning rate (tuned to $0.1$ or $0.01$).*

#### 3. Stochastic Gradient Descent (SGD)
For online, low-latency updates, the parameters are optimized sample-by-sample with dynamic epoch shuffling:
* **Online Update:** For a randomly chosen sample $(x^{(i)}, y^{(i)})$:
  $$\theta \leftarrow \theta - \alpha (h_\theta(x^{(i)}) - y^{(i)}) x^{(i)}$$

---

## 4. Evaluation Suite & The BaryMetric

To evaluate model fidelity beyond traditional standard measures, the research team designed a compound performance metric:

> [!IMPORTANT]  
> ### The Custom BaryMetric Formula
> $$\text{BaryMetric} = 0.3 \times \text{MAE} + 0.5 \times \text{RMSE} + 1000 \times (1 - R^2)$$
> *   **MAE (Mean Absolute Error):** Measures average prediction magnitude deviation.
> *   **RMSE (Root Mean Squared Error):** penalizes larger deviations heavily.
> *   **$R^2$ Coefficient of Determination:** Gauges the proportion of variance explained by the model.
> *   **Penalty Factor (1000):** Heavily penalizes models with poor generalization ($R^2 < 0.8$), rewarding robust, highly stable configurations.

---

## 5. Experimental Results & Diagnostics

### 5.1. Feature Correlation & Drivers
The correlation analysis shows highly defined linear relationships with RUL ($y$):
*   **$x_1$:** Extremely strong negative correlation ($\approx -0.9998$).
*   **$x_4$:** Strong positive correlation ($\approx 0.7828$).
*   **$x_5$:** Strong negative correlation ($\approx -0.7598$).
This highly linear signature validates the selection of Multivariable Linear Regression models.

### 5.2. Bias-Variance Diagnosis
The model computes the training $R^2$ and testing $R^2$ to systematically diagnose the state of the model:
*   **Overfitting:** $R^2_{\text{train}} > 0.9$ and $R^2_{\text{test}} < 0.7$
*   **Underfitting:** $R^2_{\text{train}} < 0.6$ and $R^2_{\text{test}} < 0.6$
*   **Robust:** $R^2_{\text{train}} > 0.8$ and $R^2_{\text{test}} > 0.8$

The system successfully converges to a **Robust** classification, showing excellent generalization on unseen test folds.

---

## 6. Project Directory Structure
```
├── Project ML-RUL Prediction-VF.ipynb  # Primary Master Notebook
├── Battery_RUL.csv                     # Raw Battery Dataset
```

---

> [!TIP]
> **Summary Recommendation:**  
> The custom analytical and iterative frameworks (OLS, Batch GD, and SGD) developed by Riyad, Rayan, and Ismail demonstrate that linear prediction models, when coupled with rigorous spectral preprocessing and outlier controls, are extremely powerful, transparent, and computationally efficient tools for battery prognostics.
