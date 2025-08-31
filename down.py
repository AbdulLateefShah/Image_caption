def count_vowels(string):
    vowels = 0
    for char in string:
        if char in eio:
            vowels += 1
    return vowels

print(count_vowels("Python is a programming language"))



# Solution

def count_vowels(string):
    vowels = 0
    for char in string:
        if char in "aeiou":
            vowels += 1
    return vowels

print(count_vowels("Python is a programming language"))