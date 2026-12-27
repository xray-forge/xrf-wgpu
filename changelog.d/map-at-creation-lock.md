+++
category = "changes"
area = "general"
+++

Creating a large `MAP_WRITE` buffer mapped no longer blocks `present` and other calls on other threads while the buffer is mapped and zeroed.
