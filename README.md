# dirigo-alazar

[![PyPI version](https://img.shields.io/pypi/v/dirigo-alazar)](https://pypi.org/project/dirigo-alazar/)

Hardware plugin for using AlazarTech digitizers with [Dirigo](https://dirigo.readthedocs.io/).


## Supported hardware

AlazarTech ATS digitizers cards.


## Installation

Install AlazarDSO, ATSApi, and the driver for your board using the
[AlazarTech Package Manager](https://www.alazartech.com/en/product/alazar-package-manager-for-windows/760/).
Open AlazarDSO and verify that it recognizes the board and can acquire data.

With your Dirigo environment active, run:

```bat
pip install dirigo-alazar
```


## Configuration

Add the following entry to `system_config.toml`.

```toml
[digitizer]
type = "alazar"
```

Save a digitizer profile for your board in the `digitizer` folder inside
the Dirigo configuration folder. In your acquisition specification, set
`digitizer_profile` to the profile filename without the `.toml` extension.

Sample profiles for the ATS9440 and ATS9870 are available in
[sample_profiles](sample_profiles/).



## Legal Disclaimer
This library is provided "as is" without any warranties, express or implied, including but not limited to the implied warranties of merchantability, fitness for a particular purpose, or non-infringement. The authors are not responsible for any damage to hardware, data loss, or other issues arising from the use or misuse of this library. Users are advised to thoroughly test this library with their specific hardware and configurations before deployment.

This library depends on the AlazarTech API and associated drivers, which must be installed and configured separately. Compatibility and performance depend on the proper installation and operation of these third-party components.

This library is an independent implementation based on publicly available documentation from AlazarTech. It is not affiliated with, endorsed by, or officially supported by AlazarTech.

Use this library at your own risk. Proper operation of hardware and compliance with applicable laws and regulations is the sole responsibility of the user.

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.


## Funding
Development has been supported in part by the National Cancer Institute of the National Institutes of Health under award numbers K99CA307867 and R01CA249151.

The content of this repository is solely the responsibility of the authors and does not necessarily represent the official views of the National Institutes of Health.
