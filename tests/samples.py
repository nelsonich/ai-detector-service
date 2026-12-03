"""Code used across tests. HUMAN_JS and AI_JS were written for the tests, not taken from anyone."""

HUMAN_JS = """let a = prompt("number")
let s = 0
for (let i = 0; i < a; i++) {
  if (i % 2 == 0) s = s + i
}
console.log(s)
"""

AI_JS = """/**
 * Returns the sum of all even numbers below the given limit.
 * @param {number} limit - Upper bound (exclusive).
 * @returns {number} The sum of even numbers.
 */
function sumEvenNumbers(limit) {
  let total = 0;

  for (let current = 0; current < limit; current += 2) {
    total += current;
  }

  return total;
}

const userInput = Number(prompt("Enter a number:"));

if (Number.isNaN(userInput)) {
  console.error("Please enter a valid number.");
} else {
  console.log(`Sum of even numbers: ${sumEvenNumbers(userInput)}`);
}
"""

PYTHON = """import sys


def mean(values):
    # empty input has no mean
    if not values:
        return None
    return sum(values) / len(values)


for line in sys.stdin:
    numbers = [float(x) for x in line.split()]
    print(mean(numbers))
"""

JAVA = """public class Counter {
\tprivate int count;

\tpublic void add(int n) {
\t\tif (n > 0 && n < 100) {
\t\t\tcount += n;
\t\t}
\t}
}
"""

GOLDEN = {"javascript_human": (HUMAN_JS, "javascript"), "javascript_ai": (AI_JS, "javascript"),
          "python": (PYTHON, "python"), "java": (JAVA, "java")}
