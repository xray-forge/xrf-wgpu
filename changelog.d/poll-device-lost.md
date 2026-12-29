+++
category = "bug-fixes"
area = "general"
+++

`Device::poll` returns the new `PollError::DeviceLost` when the device is lost before or during the poll, instead of panicking.
