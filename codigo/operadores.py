def swap(s, i, j):
    """Troca duas posições e devolve uma nova lista."""
    
    t = s.copy()
    t[i] = s[j]
    t[j] = s[i]

    return t

def insertion(s, i, j):
    """Move um elemento para outra posição da lista."""
    t = s.copy()
    novo = t.pop(i)
    t.insert(j, novo)
    return t

def two_opt(s, i, j):
    """Inverte o trecho entre as posições i e j."""
    t = s.copy()
    while i < j: 
        t[i] = s[j]
        t[j] = s[i]
        i += 1
        j -= 1

    return t

            
            

