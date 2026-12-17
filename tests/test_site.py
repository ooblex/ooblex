"""Set OOBLEX_TEST_WEB=1 and install Playwright with Chromium to test the real browser app."""

import asyncio
import os
import unittest
from http.server import SimpleHTTPRequestHandler

from test_vision import VisionServer, background
from vdoninja.signalserver import serve

from ooblex import VideoProcessor
from ooblex.vision import TASKS, Describe


class Site(SimpleHTTPRequestHandler):
    def __init__(self, *args):
        super().__init__(*args, directory="docs")

    def log_message(self, *args):
        pass


@unittest.skipUnless(os.environ.get("OOBLEX_TEST_WEB") == "1", "optional Chromium test")
class BrowserTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from playwright.async_api import async_playwright

        assets = background(self, Site)
        self.url = f"http://127.0.0.1:{assets.server_port}/"
        server = await serve("127.0.0.1", 0)
        self.addAsyncCleanup(server.wait_closed)
        self.addCleanup(server.close)
        self.host = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        playwright = await async_playwright().start()
        self.addAsyncCleanup(playwright.stop)
        browser = await playwright.chromium.launch(
            channel=os.getenv("OOBLEX_BROWSER"),
            args=[
                "--enable-unsafe-swiftshader",
                "--use-fake-device-for-media-stream",
                "--use-fake-ui-for-media-stream",
                "--autoplay-policy=no-user-gesture-required",
            ],
        )
        self.addAsyncCleanup(browser.close)
        context = await browser.new_context()
        self.page = await context.new_page()
        self.page.set_default_timeout(15000)
        self.errors = []
        self.page.on("pageerror", lambda exc: self.errors.append(str(exc)))

        # Only the test harness replaces signaling. Use the shipped SDK for real media.
        async def local_sdk(route):
            response = await route.fetch()
            script = await response.text()
            await route.fulfill(
                response=response,
                body=script
                + """
                window.VDONinjaSDK = class extends window.VDONinjaSDK {
                    constructor(options) {
                        super({...options, host:'LOCAL_HOST', stunServers:[], turnServers:false});
                    }
                };""".replace("LOCAL_HOST", self.host),
            )

        await self.page.context.route("**/vdoninja-sdk.min.js*", local_sdk)
        # VDO.Ninja requires the stream ID on media offers even after initial signaling.
        # The generic SDK monitor also accepts offers without it, so check the envelope.
        await self.page.add_init_script("""{
          const send = RTCDataChannel.prototype.send;
          RTCDataChannel.prototype.send = function(payload) {
            if (typeof payload === 'string' && payload.startsWith('{')) {
              const packet = JSON.parse(payload);
              if (packet.description) window.mediaOfferID = packet.streamID;
            }
            return send.call(this, payload);
          };
        }""")
        await self.page.goto(self.url)

    async def asyncTearDown(self):
        self.assertFalse(self.errors)

    async def test_camera_audio_output_and_effects(self):
        page = self.page
        await page.wait_for_function(
            "document.querySelector('#status').hidden && document.querySelector('#stats').textContent.includes('FPS')"
        )
        await page.click('[data-open="send"]')
        await page.click("#publish")
        await page.wait_for_function(
            "document.querySelector('#sendLabel').textContent === 'Sharing live'"
        )
        monitor = await page.context.new_page()
        monitor.on("pageerror", lambda exc: self.errors.append(str(exc)))
        await monitor.goto(await page.locator("#metrics").evaluate("a=>a.href"))
        await monitor.click("#connect button")
        await monitor.wait_for_function("document.querySelector('#face').textContent==='Detected'")
        await monitor.wait_for_function("document.querySelector('video').videoWidth>0")
        self.assertTrue(
            await page.evaluate("""() => {
            const link = document.querySelector('#viewer').value;
            return window.mediaOfferID === new URL(link).searchParams.get('view');
        }""")
        )
        await monitor.click("#stop")
        await page.bring_to_front()
        await page.click("#endShare")
        await page.click("#close")
        for mode in ["frame", "night", "edges", "original"]:
            await page.click(f'[data-effect="{mode}"]')
            await page.wait_for_function(
                "mode=>document.querySelector('#snippet').textContent.includes('effect='+mode)",
                arg=mode,
            )
        await page.click("#camera")
        await page.wait_for_function("document.querySelector('#input').srcObject?.active")
        await page.click('[data-open="sound"]')
        await page.click("#mic")
        await page.wait_for_function("document.querySelector('#meter').value > 0")
        await page.select_option("#voice", "radio")
        await page.click("#close")
        await page.click('[data-open="send"]')
        await page.click("#publish")
        await page.wait_for_function(
            "document.querySelector('#sendLabel').textContent === 'Sharing live'"
        )
        await monitor.goto(await page.locator("#metrics").evaluate("a=>a.href"))
        await monitor.reload()
        await monitor.bring_to_front()
        await monitor.click("#connect button")
        await monitor.wait_for_function(
            "document.querySelector('video').srcObject?.getAudioTracks().length===1"
        )
        await page.bring_to_front()
        await page.click("#close")
        await page.click("#reset")
        await page.wait_for_function("!document.querySelector('#input').srcObject")
        await page.set_viewport_size({"width": 375, "height": 812})
        self.assertTrue(await page.evaluate("document.body.scrollWidth<=innerWidth"))

    async def test_shared_preset_cannot_start_capture_or_sharing(self):
        page = self.page
        await page.goto(self.url + "?effect=edges&voice=radio&gain=-5&camera=1&push=public")
        await page.wait_for_function("document.querySelector('#input').currentTime>0")
        self.assertEqual(await page.input_value("#voice"), "radio")
        self.assertEqual(await page.input_value("#gain"), "-5")
        self.assertEqual(
            await page.inner_text("#snippet"), self.url + "?effect=edges&voice=radio&gain=-5"
        )
        self.assertTrue(await page.locator(".session").is_hidden())
        self.assertFalse(await page.evaluate("document.querySelector('#input').srcObject"))
        await page.click("#play")
        self.assertTrue(await page.evaluate("document.querySelector('#input').paused"))
        await page.click("#play")
        await page.click('[data-recipe="agent"]')
        self.assertIn("llms.txt", await page.inner_text("#snippet"))

    async def test_sample_fallback_never_applies_to_camera(self):
        page = self.page
        await page.route(
            "**/tracker.js",
            lambda route: route.fulfill(
                content_type="text/javascript", body='postMessage({error:"No WebGL"})'
            ),
        )
        await page.reload()
        await page.wait_for_function(
            "document.querySelector('#stats').textContent.includes('Recorded mesh')"
        )
        await page.click("#camera")
        await page.wait_for_function(
            "document.querySelector('#status').textContent.includes('unavailable')"
        )
        await page.wait_for_function(
            "!document.querySelector('#stats').textContent.includes('Recorded mesh')"
        )
        await page.click("#reset")

    async def test_phone_handoff(self):
        page = self.page
        await page.click('[data-open="phone"]')
        await page.wait_for_selector("#qr svg")
        await page.evaluate("""async () => {
            const id=new URL(document.querySelector('#join').value).searchParams.get('push');
            window.phone = new VDONinjaSDK({salt:"vdo.ninja"});
            await phone.connect();
            await phone.publish(await navigator.mediaDevices.getUserMedia({audio:true,video:true}),{streamID:id});
        }""")
        await page.wait_for_function(
            "document.querySelector('#input').srcObject?.getAudioTracks().length===1"
        )
        await page.wait_for_function("document.querySelector('#input').videoWidth>0")
        await page.click('[data-open="sound"]')
        await page.click("#embedded")
        await page.wait_for_function("document.querySelector('#meter').value>0")
        await page.bring_to_front()
        await page.click("#close")
        await page.click("#reset")
        await page.evaluate("phone.disconnect()")

    async def test_browser_to_python_and_back(self):
        page = self.page
        server = background(self, VisionServer)
        await page.click('[data-open="vision"]')
        await page.select_option("#task", "coach")
        await page.fill("#port", str(server.server_port))
        await page.click("#connectModel")
        args = (await page.input_value("#command")).split()
        self.assertEqual(args[0], "ooblex-vision")
        options = dict(zip(args[1::2], args[2::2]))
        self.assertEqual(options["--task"], "coach")
        describe = Describe(int(options["--port"]), options["--model"], TASKS[options["--task"]], 1)
        processor = VideoProcessor(
            options["--view"], options["--push"], describe, host=self.host, lan=True, data_only=True
        )
        task = asyncio.create_task(processor.serve())
        try:
            await page.wait_for_function(
                "document.querySelector('#modelState').textContent==='Loopback observation'"
            )
            self.assertEqual(
                server.request_body["messages"][0]["content"][0]["text"], TASKS["coach"]
            )
            await page.click("#endModel")
            self.assertFalse(await page.input_value("#command"))
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
