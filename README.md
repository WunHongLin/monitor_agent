Project
An agent to monitor machine anomalies.

[![Build Status](https://img.shields.io/travis/WunHongLin/monitor_agent.svg)](https://travis-ci.org/WunHongLin/monitor_agent)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This project provides an agent designed to monitor machine health and detect anomalies. It preprocesses data, trains a model, and then uses an agent to query this model for abnormal conditions. This tool is intended for system administrators and DevOps engineers responsible for maintaining the operational stability of machines.

*   Data preprocessing and model training
*   Agent-based anomaly detection
*   Support for both simulated and real-time CSV data
*   Modular skill system for handling different anomaly scenarios

## Installation

```bash
# Clone the repository
git clone https://github.com/WunHongLin/monitor_agent.git
cd monitor_agent

# Install dependencies (if any, assuming a requirements.txt is present)
# pip install -r requirements.txt
```

## Quick Start / Usage

1.  **Generate data, preprocess, and train model:**
    ```bash
    python -m data_preprocess.generate_data
    python -m data_preprocess.preprocessing
    python -m data_preprocess.train
    ```
2.  **Run the agent with fixed test data:**
    ```bash
    python agent.py
    ```
3.  **Run the agent with CSV data:**
    ```bash
    python agent.py --csv
    ```

## Configuration

The agent's behavior can be influenced by configuration settings found within the `agent.py` script and potentially in the `skills/` directory. Specific configurations for model paths and data sources are handled via command-line arguments.

## Contributing

We welcome contributions to improve the anomaly detection capabilities and overall robustness of the agent. Please refer to our [CONTRIBUTING.md](CONTRIBUTING.md) file for guidelines.

License
MIT License