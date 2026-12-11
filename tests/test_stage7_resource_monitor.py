from unittest import TestCase
from src.stage7_resource_monitor import ROOT,is_application

class MonitorTests(TestCase):
    def test_scopes_only_project_applications(self):
        self.assertTrue(is_application('python.exe',ROOT,['python','-m','src.stage7_api']))
        self.assertTrue(is_application('node.exe',ROOT,['node','./frontend/node_modules/next/dist/bin/next','start']))
        self.assertTrue(is_application('node.exe',ROOT/'frontend',['next-server']))
        self.assertFalse(is_application('python.exe',ROOT,['python','-m','src.stage7_resource_monitor']))
        self.assertFalse(is_application('node.exe','E:/OtherProject',['next-server']))
