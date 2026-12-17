Usage
=====

Requirements
------------

Lightworks requires Python 3.11 - 3.15 If not already installed, it can be downloaded from `python.org <https://www.python.org/>`_.

.. _installation:

Installation
------------

It is recommended to install Lightworks into a virtual environment, such as `venv <https://docs.python.org/3/library/venv.html/>`_. This will help to avoid conflicts with other modules. Lightworks can then be directly installed through pip with the command:

.. code-block:: console

   (.venv) $ pip install lightworks

This will also install all required dependencies for the project.

.. note::
    Lightworks has been primarily designed for interaction through Jupyter notebooks, and this is where tools such as the circuit visualization will work best. Jupyter notebooks can be accessed through the Jupyter software directly or through an IDE such as Visual Studio Code.

Importing Lightworks
--------------------

When using Lightworks, throughout the documentation the following import will be used:

.. code-block:: Python

    import lightworks as lw

Then, when using the emulator this will be imported as:

.. code-block:: Python

    from lightworks import emulator

.. note::
    These imports are not explicitly included in the majority of this documentation.

.. _mcp-server:

Using Lightworks with coding agents (MCP)
-----------------------------------------

Lightworks includes a `Model Context Protocol <https://modelcontextprotocol.io/>`_ (MCP) server, which gives coding agents accurate information about the version of Lightworks installed in a project. The server is read-only and works offline, it does not execute any code or access the network. It provides six tools:

- ``get_version`` : report the installed Lightworks version.
- ``list_api`` : list every public module, class and function.
- ``search_api`` : search the public API for classes, functions and exceptions.
- ``get_api_docs`` : return the signature and documentation for a named object.
- ``list_guides`` : list the bundled guides.
- ``read_guide`` : read one of the nine bundled guides, which cover common workflows.

The server is an optional extra, and can be installed with:

.. code-block:: console

   (.venv) $ pip install lightworks[mcp]

It communicates over stdio and is started with the ``lightworks-mcp`` command, or equivalently ``python -m lightworks.mcp``.

.. warning::
    The server should be run from the environment of the project which uses Lightworks, for example with ``uv run lightworks-mcp``, or with ``python -m lightworks.mcp`` using the project's virtual environment. Isolated runners such as ``uvx`` create a separate environment, so the server would describe a different version of Lightworks than the one the project uses.

To use the server, add it to the MCP server configuration of your client. The launch details are:

- Transport: stdio
- Command ``uv`` with arguments ``["run", "lightworks-mcp"]``, or alternatively the ``python`` executable of the project's virtual environment with arguments ``["-m", "lightworks.mcp"]``.

A generic configuration is shown below.

.. code-block:: json

    {
      "mcpServers": {
        "lightworks": {
          "command": "uv",
          "args": ["run", "lightworks-mcp"]
        }
      }
    }

The client must start the server in the project directory for ``uv run`` to find the project environment. If it does not, use ``["run", "--directory", "<project>", "lightworks-mcp"]`` as the arguments, where ``<project>`` is the path to the project.

.. note::
    On Windows, upgrading Lightworks or syncing the environment may fail while a client has the server open. Starting the server with ``python -m lightworks.mcp`` avoids this, for example with ``["run", "python", "-m", "lightworks.mcp"]`` as the arguments to ``uv``.

This should be added wherever your MCP client stores its server configuration. The location of this file, and the name of the top-level key, can differ between clients, so check the documentation for your client.