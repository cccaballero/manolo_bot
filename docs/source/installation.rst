Installation
============

From PyPI (Recommended)
-----------------------

You can install ``manolo-bot`` directly from PyPI using ``pip``:

.. code-block:: shell

   pip install manolo-bot

From Source
-----------

Clone the repository:

.. code-block:: shell

   git clone https://github.com/cccaballero/manolo_bot.git
   cd manolo_bot

Install dependencies using `uv`:

.. code-block:: shell

   uv sync --no-dev

Or using `pip`:

.. code-block:: shell

   pip install .

Installing for Development
--------------------------

If you want to contribute to the project or build the documentation locally, install the development dependencies:

.. code-block:: shell

   uv sync --dev

To build the documentation:

.. code-block:: shell

   uv run sphinx-build -b html docs/source docs/_build/html

Running tests
~~~~~~~~~~~~~

.. code-block:: shell

   uv run python -m unittest discover tests

Pre-commit hooks
~~~~~~~~~~~~~~~~

.. code-block:: shell

   pre-commit install
