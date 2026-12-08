from StableDiffusionXLColabUI.utils import main, downloader
from StableDiffusionXLColabUI.UI.reset_and_generate import ResetGenerateSettings
from StableDiffusionXLColabUI.UI.inpainting_settings import InpaintingSettings
from StableDiffusionXLColabUI.UI import all_widgets
import ipywidgets as widgets
import json
import os

def load_param(filename):
    try:
        with open(filename, 'r') as f:
            params = json.load(f)
        return params
    except FileNotFoundError:
        return {}

class UIWrapper:
    # Unused, but could be used for later
    def get_tab_index(self):
        return self.ui_tab.selected_index

    # To restart the runtime when users click the "Restart" button
    def restart(self):
        os.kill(os.getpid(), 9)

    def refresh_vae_selection(self):
        self.inpaint.vae_link_widget.options = self.inpaint.refresh_model()

    # Reload the combobox options
    def refresh_model(self):
        saved_models = load_param(f"{self.base_path}/Saved Parameters/URL/urls.json").get("Checkpoint")
        saved_hf_models = saved_models["hugging_face"] if saved_models and "hugging_face" in saved_models else []
        if not saved_models:
            model_options = []
        else:
            model_options = list(saved_models["keyname_to_url"].keys())
        self.model_widget.options = model_options + saved_hf_models

    # Displaying the submit button
    def reload_submit_button(self):
        if not self.is_downloading:
            self.submit_settings.layout.visibility = "visible"

    # Running the image generation
    def generate_value(self, inpaint):
        inpaint.model_widget.value = self.model_widget.value

        values_dictionary_for_generation = all_widgets.import_values(inpaint)
        with self.generation_output:
            self.value_list = values_dictionary_for_generation["inpaint"]
            if not self.has_load_model:
                self.value_list[2] = self.model_widget.value

            self.submit_settings.layout.visibility = "hidden"
            self.model_output.clear_output()

            try:
                main.run(self.value_list,
                         self.hf_token.value,
                         self.civit_token.value,
                         self.generation_output,
                         [self.seed, self.freeze.value],
                         values_dictionary_for_generation,
                         [
                            [inpaint.vae_link_widget, inpaint.vae_config],
                            inpaint.model_widget,
                         ],
                         self.base_path,
                         self.main_parameter,
                )
                self.has_load_model = True
            except Exception as e:
                print(f"Generation interrupted by an error.\n Error: {e}")

            # Unused failsafe, but could be useful in rare moments
            if self.model_widget.value.startswith(("https://", "http://")):
                self.model_widget.value, _ = os.path.splitext(os.path.basename(downloader.download_file(self.model_widget.value, "Checkpoint", self.hf_token.value, self.civit_token.value, self.base_path)))

            self.refresh_model()
            self.reload_submit_button()
            self.refresh_vae_selection()

    # Download models from model widget
    def load_model(self, url, hf_token, civit_token, base_path):
        # Initialize
        self.model_output.clear_output()
        progress_label = widgets.Label(value="Downloading...")
        progress_bar = widgets.IntProgress(value=0, min=0, max=100)
        warning_label = widgets.Label(value="The UI might be unresponsive at the moment. Please wait...")
        self.model_settings.children = [
            progress_label,
            progress_bar,
            self.model_label,
            widgets.HBox([
                self.model_widget, self.model_load_widget
            ]),
            warning_label,
        ]

        # Download
        self.loaded_model, _ = os.path.splitext(os.path.basename(downloader.download_file(url, "Checkpoint", hf_token, civit_token, base_path, tqdm=False, widget=progress_bar)))
        self.refresh_model()
        self.model_widget.value = self.loaded_model
        self.model_settings.children = [
            self.model_output,
            self.model_label,
            widgets.HBox([
                self.model_widget, self.model_load_widget
            ]),
        ] if not self.has_load_model else [
            self.model_output,
            self.model_label,
            widgets.HBox([
                self.model_widget, self.model_load_widget
            ]),
            self.restart_button,
        ]

        # Output
        if url.count("/") == 1: # For Hugging Face's models
            output_msg = f"{self.loaded_model} is a Hugging Face model's format."
        else: # For any non-Hugging Face's models
            output_msg = f"{self.loaded_model} has been downloaded."

        if not self.has_load_model:
            follow_up_msg = "Click `Generate` to use it."
        else:
            follow_up_msg = "Restart the runtime to apply changes of the model."

        with self.model_output:
            print(f"{output_msg} {follow_up_msg}")

    def __init__(self, cfg, base_path): # cfg as a dictionary
        # Creating the tab
        self.ui_tab = widgets.Tab()
        self.generation_output = widgets.Output()
        self.value_list = []
        self.base_path = base_path
        self.draw = False
        self.main_parameter = "main_parameters"

        # Instantiate other classes
        self.inpaint = InpaintingSettings(cfg["inpaint"], base_path)
        self.reset_generate = ResetGenerateSettings(self.inpaint)

        # Wrapping widgets for seed
        self.seed = widgets.IntText(description="Seed")
        self.freeze = widgets.Checkbox(description="Use the same seed")
        self.seed_info = widgets.Label(value="You can input -1 and uncheck the 'Use the same seed' checkbox to use random seed.")

        self.seed_section = widgets.VBox([
            widgets.HBox([self.seed, self.freeze]),
            self.seed_info
        ])

        # Wrapping widgets for token and seed
        token_dict = load_param(f"{base_path}/Saved Parameters/Token/token.json")
        self.civit_label = widgets.Label(value="CivitAI:")
        self.hf_label = widgets.Label(value="Hugging Face:")

        self.civit_token = widgets.Password(placeholder="Avoid unauthorized error", value=token_dict.get("civit_token", ""))
        self.hf_token = widgets.Password(placeholder="Avoid unauthorized error", value=token_dict.get("hf_token", ""))

        self.token_section = widgets.HBox([
            widgets.VBox([self.civit_label, self.civit_token]),
            widgets.VBox([self.hf_label, self.hf_token])
        ])
        self.seed_and_token_section = widgets.VBox([self.seed_section, self.token_section])

        # Wrapping the model widget
        self.loaded_model = ""
        self.has_load_model = False
        self.is_downloading = False
        self.restart_button = widgets.Button(description="Restart")
        self.model_label = widgets.Label(value="Model:")
        self.model_widget = widgets.Combobox(
            value=self.inpaint.model_widget.value,
            ensure_option=False
        )
        self.model_load_widget = widgets.Button(
            description="📥",
            layout=widgets.Layout(width="40px")
        )
        self.model_output = widgets.Output()

        self.refresh_model()
        self.model_load_widget.on_click(lambda b: self.load_model(self.model_widget.value, self.hf_token.value, self.civit_token.value, self.base_path))
        self.restart_button.on_click(lambda b: self.restart())

        self.model_settings = widgets.VBox([
            self.model_output,
            self.model_label,
            widgets.HBox([
                self.model_widget, self.model_load_widget
            ]),
        ])

        # Wrapping widgets for reset
        self.reset_settings = self.reset_generate.wrap_settings("reset")
        self.reset_section = widgets.HBox([self.reset_settings])

        # Wrapping additional widgets
        self.additional_widgets = widgets.VBox([self.seed_and_token_section, self.reset_section])

        # Wrapping the Inpainting
        self.inpaint_output = widgets.Output()

        # Creating the UI
        border = widgets.HTML(value="<hr>")
        self.ui_tab.children = [
            widgets.VBox([self.inpaint_output, self.model_settings, border, self.inpaint.wrap_settings(), self.additional_widgets]),
        ]
        ui_titles = ["Inpainting 🖼️🖌️"]
        for i, title in enumerate(ui_titles):
            self.ui_tab.set_title(i, title)

        self.submit_settings = self.reset_generate.wrap_settings("submit")
        self.ui_bottom = widgets.HBox([self.submit_settings])

        self.ui = widgets.VBox([self.ui_tab, self.ui_bottom])
