
import mineru
import pkgutil
import sys

print("MinerU path:", mineru.__path__)
print("MinerU dir:", dir(mineru))

# Attempt to find submodules
for importer, modname, ispkg in pkgutil.walk_packages(mineru.__path__, mineru.__name__ + "."):
    print(modname)
