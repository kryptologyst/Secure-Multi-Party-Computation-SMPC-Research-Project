# Secure Multi-Party Computation (SMPC) Research Project

A comprehensive research and educational project demonstrating Secure Multi-Party Computation protocols for privacy-preserving computation.

## ⚠️ Important Notice

**This project is for research and educational purposes only.** It demonstrates concepts and techniques related to Secure Multi-Party Computation (SMPC) for academic study and defensive security research.

### Key Limitations
- **Not for Production Use**: This code is not intended for production security operations
- **Educational Demonstration**: All implementations are simplified for learning purposes
- **No Security Guarantees**: The cryptographic implementations are for demonstration only
- **Defensive Focus**: This project focuses exclusively on defensive security research and education

See [DISCLAIMER.md](DISCLAIMER.md) for complete information.

## Quick Start

### Prerequisites

- Python 3.10+
- pip or conda package manager

### Installation

1. Clone the repository:
```bash
git clone https://github.com/kryptologyst/Secure-Multi-Party-Computation-SMPC-Research-Project.git
cd Secure-Multi-Party-Computation-SMPC-Research-Project
```

2. Install dependencies:
```bash
pip install -e .
```

3. Run the demo:
```bash
python scripts/demo.py
```

### Interactive Demos

#### Streamlit Dashboard
```bash
streamlit run demo/streamlit_app.py
```

#### Gradio Interface
```bash
python demo/gradio_app.py
```

## Project Structure

```
├── src/smpc/                 # Main source code
│   ├── models/              # SMPC protocol implementations
│   │   ├── secret_sharing.py
│   │   ├── secure_aggregation.py
│   │   └── encrypted_inference.py
│   ├── data/                # Data processing modules
│   │   ├── synthetic_data.py
│   │   └── data_loader.py
│   ├── eval/                # Evaluation modules
│   │   ├── metrics.py
│   │   ├── privacy_evaluation.py
│   │   └── performance_evaluation.py
│   ├── viz/                 # Visualization modules
│   │   ├── plots.py
│   │   └── dashboards.py
│   └── utils/               # Utility modules
│       ├── config.py
│       └── logging.py
├── configs/                 # Configuration files
├── scripts/                 # Utility scripts
├── tests/                   # Test files
├── demo/                    # Demo applications
├── assets/                  # Generated plots and models
└── data/                    # Data directories
```

## SMPC Protocols

### 1. Secret Sharing
Implements Shamir's Secret Sharing scheme for secure data distribution.

**Features:**
- Threshold-based access control
- Homomorphic operations (addition, multiplication)
- Information-theoretic security
- Collusion resistance

**Example Usage:**
```python
from smpc.models.secret_sharing import SecretSharing

# Initialize secret sharing
ss = SecretSharing(threshold=2, n_shares=3)

# Share a secret
secret = 42
shares = ss.share_secret(secret)

# Reconstruct the secret
reconstructed = ss.reconstruct_secret(shares)
print(f"Original: {secret}, Reconstructed: {reconstructed}")
```

### 2. Secure Aggregation
Implements secure aggregation for federated learning with differential privacy.

**Features:**
- Differential privacy guarantees
- Secure gradient aggregation
- Privacy-utility tradeoff analysis
- Scalable to multiple parties

**Example Usage:**
```python
from smpc.models.secure_aggregation import SecureAggregation
import torch

# Initialize secure aggregation
sa = SecureAggregation(n_parties=3, threshold=2, noise_multiplier=1.1)

# Simulate federated learning round
gradients = [torch.randn(100) for _ in range(3)]
results = sa.simulate_federated_round(gradients)

print(f"Privacy budget: ε={results['privacy_budget']['epsilon']:.3f}")
```

### 3. Encrypted Inference
Implements homomorphic encryption for privacy-preserving machine learning inference.

**Features:**
- Homomorphic encryption simulation
- Encrypted model inference
- Performance benchmarking
- Communication cost analysis

**Example Usage:**
```python
from smpc.models.encrypted_inference import EncryptedInference
import torch

# Initialize encrypted inference
ei = EncryptedInference(poly_modulus_degree=8192)

# Perform encrypted inference
input_data = torch.randn(100)
results = ei.perform_encrypted_inference(input_data)

print(f"Inference time: {results['inference_time']:.3f}s")
```

## Evaluation and Analysis

### Privacy Evaluation
Comprehensive privacy analysis including:
- Differential privacy accounting
- Privacy-utility tradeoffs
- Attack resistance assessment
- Risk analysis

### Performance Evaluation
Performance benchmarking including:
- Execution time analysis
- Memory usage profiling
- Communication overhead
- Scalability assessment

### Visualization
Interactive visualizations for:
- Privacy-utility tradeoffs
- Performance comparisons
- Security analysis
- Communication overhead

## Testing

Run the test suite:
```bash
pytest tests/
```

Run specific test modules:
```bash
pytest tests/test_secret_sharing.py
pytest tests/test_secure_aggregation.py
pytest tests/test_encrypted_inference.py
```

## Synthetic Data Generation

The project includes comprehensive synthetic data generation for:
- Federated learning scenarios
- Secret sharing demonstrations
- Encrypted inference testing
- Privacy-utility analysis

**Example:**
```python
from smpc.data.synthetic_data import SyntheticDataGenerator

# Initialize data generator
generator = SyntheticDataGenerator(n_parties=3, n_samples=1000)

# Generate federated learning data
federated_data = generator.generate_federated_learning_data(
    data_type="classification", n_classes=2, non_iid_ratio=0.3
)
```

## Configuration

Configuration is managed through YAML files in the `configs/` directory:

- `default.yaml`: Default configuration
- Custom configurations can be created for specific experiments

**Example Configuration:**
```yaml
models:
  secret_sharing:
    threshold: 2
    n_shares: 3
    field_size: 2147483647
  secure_aggregation:
    noise_multiplier: 1.1
    max_grad_norm: 1.0
```

## Usage Examples

### Basic Secret Sharing Demo
```python
from smpc.models.secret_sharing import SecretSharing

# Create secret sharing scheme
ss = SecretSharing(threshold=2, n_shares=3)

# Share secrets
secrets = [30, 45, 25]
shares_list = [ss.share_secret(secret) for secret in secrets]

# Reconstruct secrets
reconstructed = [ss.reconstruct_secret(shares) for shares in shares_list]

print(f"Original: {secrets}")
print(f"Reconstructed: {reconstructed}")
```

### Federated Learning Simulation
```python
from smpc.models.secure_aggregation import SecureAggregation
import torch

# Initialize secure aggregation
sa = SecureAggregation(n_parties=3, threshold=2)

# Simulate multiple rounds
for round in range(10):
    gradients = [torch.randn(100) for _ in range(3)]
    results = sa.simulate_federated_round(gradients)
    print(f"Round {round}: ε={results['privacy_budget']['epsilon']:.3f}")
```

### Privacy Analysis
```python
from smpc.eval.privacy_evaluation import PrivacyEvaluator

# Initialize privacy evaluator
evaluator = PrivacyEvaluator()

# Evaluate differential privacy
results = evaluator.evaluate_differential_privacy(
    epsilon=1.0, delta=1e-5, sensitivity=1.0, n_queries=1
)

print(f"Privacy Level: {results['privacy_level']}")
print(f"Privacy Risk: {results['privacy_risk']}")
```

## Research Applications

This project supports research in:
- Privacy-preserving machine learning
- Federated learning security
- Cryptographic protocol analysis
- Privacy-utility tradeoffs
- Secure multi-party computation

## Educational Use

Suitable for:
- Cryptography courses
- Privacy-preserving ML courses
- Security research education
- Protocol analysis training

## Contributing

Contributions are welcome for:
- Additional SMPC protocols
- Improved implementations
- Enhanced visualizations
- Extended documentation
- Bug fixes and improvements

Please ensure all contributions maintain the educational and research focus of the project.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## References

- [Shamir's Secret Sharing](https://en.wikipedia.org/wiki/Shamir%27s_Secret_Sharing)
- [Differential Privacy](https://en.wikipedia.org/wiki/Differential_privacy)
- [Homomorphic Encryption](https://en.wikipedia.org/wiki/Homomorphic_encryption)
- [Federated Learning](https://en.wikipedia.org/wiki/Federated_learning)

## Contact

For questions about this project, please contact the research team through the project repository at [github.com/kryptologyst](https://github.com/kryptologyst).

## Disclaimer

This project is designed for research and educational purposes only. It demonstrates concepts and techniques related to Secure Multi-Party Computation (SMPC) for academic study and defensive security research.

**Important Limitations:**
- Not for production use
- Educational demonstration only
- No security guarantees
- Defensive focus only

See [DISCLAIMER.md](DISCLAIMER.md) for complete information.

---

**Repository**: [github.com/kryptologyst/Secure-Multi-Party-Computation-SMPC-Research-Project](https://github.com/kryptologyst/Secure-Multi-Party-Computation-SMPC-Research-Project)
# Secure-Multi-Party-Computation-SMPC-Research-Project
