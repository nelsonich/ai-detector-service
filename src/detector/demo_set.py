import json
from pathlib import Path

OUTPUT = Path("data/demo.jsonl")

SAMPLES = [
    # Python — Human
    ("python", "def add(a, b):\n    return a + b\n", "human", "human"),
    ("python", "def greet(name):\n    message = 'Hello ' + name\n    return message\n", "human", "human"),

    # Python — AI plain
    ("python", "def is_even(number):\n    return number % 2 == 0\n", "ai", "ai_plain"),
    ("python", "def count_vowels(text):\n    vowels = 'aeiou'\n    return sum(1 for char in text.lower() if char in vowels)\n", "ai", "ai_plain"),
    ("python", "def reverse_string(text):\n    return text[::-1]\n", "ai", "ai_plain"),
    ("python", "def factorial(n):\n    if n < 0:\n        raise ValueError('Negative numbers are not allowed')\n    result = 1\n    for value in range(2, n + 1):\n        result *= value\n    return result\n", "ai", "ai_plain"),
    ("python", "def remove_duplicates(items):\n    return list(dict.fromkeys(items))\n", "ai", "ai_plain"),
    ("python", "def get_word_count(sentence):\n    return len(sentence.split())\n", "ai", "ai_plain"),
    ("python", "def find_common_items(first, second):\n    return list(set(first) & set(second))\n", "ai", "ai_plain"),
    ("python", "def calculate_discount(price, percentage):\n    return price * (1 - percentage / 100)\n", "ai", "ai_plain"),
    ("python", "def get_longest_word(words):\n    return max(words, key=len) if words else None\n", "ai", "ai_plain"),
    ("python", "def calculate_average(numbers):\n    return sum(numbers) / len(numbers)\n", "ai", "ai_plain"),

    # Python — AI beginner-style
    ("python", "def count_positive(numbers):\n    count = 0\n    for number in numbers:\n        if number > 0:\n            count += 1\n    return count\n", "adversarial", "ai_beginner"),
    ("python", "def get_smallest(numbers):\n    smallest = numbers[0]\n    for number in numbers:\n        if number < smallest:\n            smallest = number\n    return smallest\n", "adversarial", "ai_beginner"),
    ("python", "def sum_digits(number):\n    total = 0\n    number = abs(number)\n    while number > 0:\n        total += number % 10\n        number //= 10\n    return total\n", "adversarial", "ai_beginner"),
    ("python", "def is_palindrome(word):\n    word = word.lower()\n    return word == word[::-1]\n", "adversarial", "ai_beginner"),
    ("python", "def find_even(numbers):\n    result = []\n    for number in numbers:\n        if number % 2 == 0:\n            result.append(number)\n    return result\n", "adversarial", "ai_beginner"),
    ("python", "def count_letters(text):\n    counts = {}\n    for letter in text:\n        if letter.isalpha():\n            if letter in counts:\n                counts[letter] += 1\n            else:\n                counts[letter] = 1\n    return counts\n", "adversarial", "ai_beginner"),
    ("python", "def multiplication_table(number):\n    result = []\n    for i in range(1, 11):\n        result.append(number * i)\n    return result\n", "adversarial", "ai_beginner"),
    ("python", "def remove_negative(numbers):\n    result = []\n    for number in numbers:\n        if number >= 0:\n            result.append(number)\n    return result\n", "adversarial", "ai_beginner"),
    ("python", "def calculate_power(base, exponent):\n    result = 1\n    for i in range(exponent):\n        result *= base\n    return result\n", "adversarial", "ai_beginner"),
    ("python", "def find_max(nums):\n    max_num = nums[0]\n    for n in nums:\n        if n > max_num:\n            max_num = n\n    return max_num\n", "adversarial", "ai_beginner"),

    # JavaScript — AI plain
    ("javascript", "function isEven(number) {\n    return number % 2 === 0;\n}\n", "ai", "ai_plain"),
    ("javascript", "function reverseString(text) {\n    return text.split('').reverse().join('');\n}\n", "ai", "ai_plain"),
    ("javascript", "function countWords(sentence) {\n    return sentence.trim().split(/\\s+/).length;\n}\n", "ai", "ai_plain"),
    ("javascript", "function calculateTotal(prices) {\n    return prices.reduce((sum, price) => sum + price, 0);\n}\n", "ai", "ai_plain"),
    ("javascript", "function removeDuplicates(items) {\n    return [...new Set(items)];\n}\n", "ai", "ai_plain"),
    ("javascript", "function getLongestWord(words) {\n    return words.reduce((longest, word) => word.length > longest.length ? word : longest, '');\n}\n", "ai", "ai_plain"),
    ("javascript", "function factorial(number) {\n    if (number < 0) throw new Error('Invalid number');\n    let result = 1;\n    for (let i = 2; i <= number; i++) result *= i;\n    return result;\n}\n", "ai", "ai_plain"),
    ("javascript", "function capitalize(text) {\n    return text.charAt(0).toUpperCase() + text.slice(1);\n}\n", "ai", "ai_plain"),
    ("javascript", "function findCommon(a, b) {\n    return a.filter(item => b.includes(item));\n}\n", "ai", "ai_plain"),
    ("javascript", "function calculateDiscount(price, percent) {\n    return price * (1 - percent / 100);\n}\n", "ai", "ai_plain"),


# JavaScript — AI beginner-style

    ("javascript", "function countPositive(numbers) {\n    let count = 0;\n    for (let i = 0; i < numbers.length; i++) {\n        if (numbers[i] > 0) count++;\n    }\n    return count;\n}\n", "adversarial", "ai_beginner"),

    ("javascript", "function findSmallest(numbers) {\n    let smallest = numbers[0];\n    for (let i = 1; i < numbers.length; i++) {\n        if (numbers[i] < smallest) smallest = numbers[i];\n    }\n    return smallest;\n}\n", "adversarial", "ai_beginner"),

    ("javascript", "function sumDigits(number) {\n    let total = 0;\n    number = Math.abs(number);\n    while (number > 0) {\n        total += number % 10;\n        number = Math.floor(number / 10);\n    }\n    return total;\n}\n", "adversarial", "ai_beginner"),

    ("javascript", "function isPalindrome(word) {\n    word = word.toLowerCase();\n    let reversed = word.split('').reverse().join('');\n    return word === reversed;\n}\n", "adversarial", "ai_beginner"),

    ("javascript", "function findEven(numbers) {\n    let result = [];\n    for (let i = 0; i < numbers.length; i++) {\n        if (numbers[i] % 2 === 0) result.push(numbers[i]);\n    }\n    return result;\n}\n", "adversarial", "ai_beginner"),

    ("javascript", "function countLetters(text) {\n    let counts = {};\n    for (let i = 0; i < text.length; i++) {\n        let letter = text[i].toLowerCase();\n        if (letter >= 'a' && letter <= 'z') {\n            counts[letter] = (counts[letter] || 0) + 1;\n        }\n    }\n    return counts;\n}\n", "adversarial", "ai_beginner"),

    ("javascript", "function multiplicationTable(number) {\n    let result = [];\n    for (let i = 1; i <= 10; i++) {\n        result.push(number * i);\n    }\n    return result;\n}\n", "adversarial", "ai_beginner"),

    ("javascript", "function removeNegative(numbers) {\n    let result = [];\n    for (let i = 0; i < numbers.length; i++) {\n        if (numbers[i] >= 0) result.push(numbers[i]);\n    }\n    return result;\n}\n", "adversarial", "ai_beginner"),

    ("javascript", "function calculatePower(base, exponent) {\n    let result = 1;\n    for (let i = 0; i < exponent; i++) {\n        result = result * base;\n    }\n    return result;\n}\n", "adversarial", "ai_beginner"),

    ("javascript", "function findMaximum(numbers) {\n    let maximum = numbers[0];\n    for (let i = 1; i < numbers.length; i++) {\n        if (numbers[i] > maximum) maximum = numbers[i];\n    }\n    return maximum;\n}\n", "adversarial", "ai_beginner"),
]

def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open("w", encoding="utf-8") as file:
        for language, code, label, group in SAMPLES:
            file.write(json.dumps({
                "language": language,
                "code": code,
                "label": label,
                "group": group,
            }) + "\n")

    print(f"Created {len(SAMPLES)} samples at {OUTPUT}")

if __name__ == "__main__":
    main()

