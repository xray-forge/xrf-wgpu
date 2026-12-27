+++
category = "changes"
area = "dx12"
+++

Creating a resource, and destroying the heap of the last one freed from it, no longer hold the memory allocator's lock, so other threads creating resources wait less.
