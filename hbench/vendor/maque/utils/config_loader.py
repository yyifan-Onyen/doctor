# Copied from MAQuE (https://github.com/gonglinlu/MAQuE), Apache License 2.0; see hbench/NOTICE.
# Source: https://github.com/gonglinlu/MAQuE/blob/78590f86b4a132b4f21c90932cc6e646ed9513e8/src/utils/config_loader.py
# Upstream commit 78590f86b4a132b4f21c90932cc6e646ed9513e8; sha256 of the original file 19cbc1644701bbbd7a4b908af59271f08821f993aa844983378338fa12378b57
# MODIFIED for hbench (digital_doctor), 2026-12-02: none (verbatim).
import configparser

class ConfigLoader:
    def __init__(self, config_path):
        self.config = configparser.ConfigParser(inline_comment_prefixes=("#",))
        self.config.read(config_path)

    def get(self, section, key):
        return self.config[section][key]

    def get_section(self, section):
        return dict(self.config.items(section))
    
    def get_all_configs(self):
        non_empty_values = {}
        for section in self.config.sections():
            section_data = {
                key: value for key, value in self.config.items(section) if value.strip()
            }
            if section_data:
                non_empty_values[section] = section_data
        return non_empty_values
    
    def to_dict(self):
        return {section: dict(self.config.items(section)) for section in self.config.sections()}

    @staticmethod
    def from_dict(config_dict):
        instance = ConfigLoader.__new__(ConfigLoader)
        instance.config = configparser.ConfigParser(inline_comment_prefixes=("#",))
        for section, values in config_dict.items():
            instance.config.add_section(section)
            for key, value in values.items():
                instance.config.set(section, key, value)
        return instance
