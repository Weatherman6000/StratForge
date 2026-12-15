def test_research_package_is_importable() -> None:
    import stratforge_research

    assert stratforge_research.__name__ == "stratforge_research"
