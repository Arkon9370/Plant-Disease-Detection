"""Exercise the application in a real browser against a running server."""
import os
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
URL = os.getenv("TEST_BASE_URL", "http://127.0.0.1:8000")


def main():
    config = {}
    if executable := os.getenv("TEST_CHROMIUM"):
        config["executable_path"] = executable
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(**config)
        desktop = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors = []
        desktop.on("pageerror", lambda error: errors.append(str(error)))
        desktop.goto(URL)
        expect(desktop.get_by_role("heading", name="What’s on your leaf?")).to_be_visible()
        expect(desktop.get_by_role("button", name="Analyze leaf")).to_be_disabled()
        desktop.get_by_role("button", name="Tomato").click()
        expect(desktop.locator("#results")).to_be_visible()
        expect(desktop.locator("#crop")).to_have_text("Tomato")
        expect(desktop.locator("#heatmap-toggle")).to_be_checked()
        heatmap = desktop.locator("#result-image").get_attribute("src")
        desktop.get_by_label("Show Grad-CAM overlay").uncheck()
        expect(desktop.get_by_alt_text("Original leaf photo")).to_be_visible()
        assert desktop.locator("#result-image").get_attribute("src") != heatmap
        desktop.get_by_text("Other possible matches").click()
        expect(desktop.locator("#alternatives li")).to_have_count(2)
        desktop.get_by_role("link", name="Photo guide").click()
        assert desktop.locator("#guide").evaluate("(node) => node.open")

        desktop.locator("#photo").set_input_files(ROOT / "static/samples/apple.jpg")
        expect(desktop.locator("#preview")).to_be_visible()
        desktop.get_by_role("button", name="Analyze leaf").click()
        expect(desktop.locator("#crop")).to_have_text("Apple")
        desktop.locator("#drop-zone").evaluate("""async (zone) => {
          const response = await fetch(document.querySelector('[data-name="Corn"]').dataset.url);
          const transfer = new DataTransfer();
          transfer.items.add(new File([await response.blob()], "corn.jpg", {type: "image/jpeg"}));
          zone.dispatchEvent(new DragEvent("drop", {bubbles: true, cancelable: true, dataTransfer: transfer}));
        }""")
        expect(desktop.locator("#chosen-name")).to_have_text("corn.jpg")
        desktop.get_by_role("button", name="Analyze leaf").click()
        expect(desktop.locator("#crop")).to_have_text("Corn")
        desktop.locator("#photo").set_input_files({
            "name": "invalid.jpg", "mimeType": "image/jpeg", "buffer": b"invalid",
        })
        desktop.get_by_role("button", name="Analyze leaf").click()
        expect(desktop.get_by_role("alert")).to_contain_text("could not be opened")
        assert not errors, errors

        mobile = browser.new_page(viewport={"width": 390, "height": 844}, is_mobile=True,
                                  device_scale_factor=2, has_touch=True)
        mobile.goto(URL)
        assert mobile.evaluate("document.documentElement.scrollWidth === window.innerWidth")
        mobile.get_by_role("button", name="Corn").click()
        expect(mobile.locator("#crop")).to_have_text("Corn")
        expect(mobile.get_by_text("Suggested next step")).to_be_visible()
        assert mobile.evaluate("document.documentElement.scrollWidth === window.innerWidth")
        if screenshots := os.getenv("TEST_SCREENSHOTS"):
            path = Path(screenshots)
            path.mkdir(parents=True, exist_ok=True)
            desktop.goto(URL)
            desktop.screenshot(path=path / "desktop.png", full_page=True)
            mobile.screenshot(path=path / "mobile-result.png", full_page=True)
        browser.close()
    print("Passed desktop sample, file picker, drag and drop, Grad-CAM toggle, invalid upload, photo guide and mobile checks.")


if __name__ == "__main__":
    main()
