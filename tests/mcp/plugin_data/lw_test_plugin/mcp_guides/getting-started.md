---
title: Getting started
summary: Using the test extension.
order: 1
requires:
---

# Getting started

Connect to a test device by name.

```python
from lw_test_plugin import connect

device = connect("a")
assert device.name == "a"
```
